"""Stage 2 of MIRROR: learn a latent MDP symmetry from a collected dataset.

Example::

    python -m mirror.train_symmetry --exp robosuite_drawer_open_mirror --seed 1

Needs the datasets of ``mirror.collect_data`` with the observation features
added by ``mirror.add_obs_feature``. Checkpoints are written to
``data/symmetry_models/<exp>/seed_<seed>/<step>/``.
"""

import argparse

from mirror.data.datasets import SymmetryDataset
from mirror.symmetry.symmetry_trainer import SymmetryTrainer
from mirror.networks.utils import freeze_network
from mirror.envs import build_vec_env, load_env_spec
from mirror.networks.factory import (
    load_obs_autoencoder,
    load_obs_raw_autoencoder,
    load_action_autoencoder,
    load_generator,
    load_symmetry_discriminator,
    load_reward_normalizer,
)
from mirror.networks.normalizers import configure_latent_normalizers
from mirror.utils.config import (
    load_yaml_config,
    resolve_seed_path,
    select_train_dataset_config,
    get_debug_config,
)
from mirror.utils.runtime import setup_runtime


def parse_args() -> argparse.Namespace:
    """Parse command line options for latent MDP symmetry training."""
    parser = argparse.ArgumentParser(
        description="Train the latent MDP symmetry model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Experiment/config selection.
    experiment_args = parser.add_argument_group("experiment")
    experiment_args.add_argument(
        "--exp",
        type=str,
        required=True,
        metavar="NAME",
        help="Experiment config name under configs/symmetry, without the .yaml suffix.",
    )
    experiment_args.add_argument(
        "--seed",
        type=int,
        required=True,
        metavar="INT",
        help="Random seed. Also selects the seed_<seed> dataset and checkpoint folders.",
    )

    # Runtime controls.
    runtime_args = parser.add_argument_group("runtime")
    runtime_args.add_argument(
        "--debug",
        action="store_true",
        help=(
            "Quick smoke test: set num_steps to 1, train on the eval dataset, and "
            "load the step-0 observation-feature checkpoint written by a --debug run."
        ),
    )
    return parser.parse_args()


def build_symmetry_dataset(
    dataset_config,
    observation_modes,
    seed,
    *,
    load_raw_obs,
):
    """Build a transition dataset for symmetry training.

    Args:
        dataset_config: Dataset config with a ``path`` that may contain
            ``RANDOM_SEED``, and an optional ``portion``.
        observation_modes: Observation modes whose features form the latent
            observation.
        seed: Random seed used to resolve the dataset path.
        load_raw_obs: Whether to also load raw observations (for
            visualization).

    Returns:
        Dataset of transitions with reward vectors.
    """
    return SymmetryDataset(
        hdf5_path=resolve_seed_path(dataset_config["path"], seed),
        observation_modes=observation_modes,
        load_raw_obs=load_raw_obs,
        portion=dataset_config.get("portion", 1.0),
    )


def main():
    """Train the symmetry model for one experiment and seed."""
    args = parse_args()

    # Load YAML config.
    config = load_yaml_config(f"configs/symmetry/{args.exp}.yaml")
    if args.debug:
        config = get_debug_config(config)

    # Set seed and device.
    seed, device = setup_runtime(config, args.seed)

    # Unpack config sections.
    basic_config = config["basic"]
    symmetry_train_config = config["symmetry_train"]

    # Set up VAE and generators.
    env_config = config["env"]
    obs_modes = env_config["observation_modes"]
    env_spec = load_env_spec(basic_config["env_spec"])
    env = build_vec_env(env_spec, num_envs=2, seed=seed, env_kwargs=env_config)

    # Get spaces.
    obs_raw_space = env.observation_space
    action_space = env.action_space
    action_dim = action_space.shape[0]
    reward_dim = basic_config["reward_dim"]

    # Set up encoders.
    train_generator = load_generator(config['group_train'])
    eval_generator = load_generator(config['group_eval'])
    obs_raw_autoencoder = load_obs_raw_autoencoder(config, obs_space=obs_raw_space, load_checkpoint=True)
    obs_autoencoder = load_obs_autoencoder(config, obs_dim=obs_raw_autoencoder.latent_dim)
    action_autoencoder = load_action_autoencoder(config, action_dim=action_dim)

    # Freeze autoencoders.
    freeze_network(obs_raw_autoencoder)
    obs_raw_autoencoder.eval()

    # Set up discriminator.
    discriminator = load_symmetry_discriminator(
        config,
        obs_raw_space=obs_raw_space,
        obs_dim=obs_raw_autoencoder.latent_dim,
        action_dim=action_dim,
        reward_dim=reward_dim,
    )

    # Get datasets.
    lie_dim = basic_config["lie_dim"]
    num_equiv_action = basic_config["num_equiv_action"]
    num_equiv_obs = basic_config["num_equiv_obs"]

    # Set up datasets.
    train_dataset_config = select_train_dataset_config(
        config,
        args.debug,
        debug_message="Debug mode: using eval dataset for both train and eval",
    )
    eval_dataset_config = config['eval_dataset']

    train_dataset = build_symmetry_dataset(
        train_dataset_config,
        obs_modes,
        seed,
        load_raw_obs=False,
    )
    eval_dataset = build_symmetry_dataset(
        eval_dataset_config,
        obs_modes,
        seed,
        load_raw_obs=False,
    )
    vis_dataset = build_symmetry_dataset(
        eval_dataset_config,
        obs_modes,
        seed,
        load_raw_obs=True,
    )

    obs_normalizer, action_normalizer, obs_raw_normalizer = configure_latent_normalizers(
        config=config,
        stats_dataset=train_dataset,
        obs_modes=obs_modes,
        obs_raw_space=obs_raw_space,
        action_space=action_space,
        obs_raw_autoencoder=obs_raw_autoencoder,
        obs_autoencoder=obs_autoencoder,
        action_autoencoder=action_autoencoder,
    )
    reward_normalizer = load_reward_normalizer(config, reward_dim=reward_dim)
    reward_normalizer.set_global_x_stats(*train_dataset.get_stats("reward_values"))
    discriminator.set_obs_normalizer(obs_normalizer)
    discriminator.set_action_normalizer(action_normalizer)
    discriminator.set_reward_normalizer(reward_normalizer)

    # Set up visualization function.
    vis_obs_func = env_spec.visualize_obs
    vis_action_func = env_spec.visualize_action

    trainer = SymmetryTrainer(
        exp_name=args.exp,
        observation_modes=obs_modes,
        obs_autoencoder=obs_autoencoder,
        obs_raw_autoencoder=obs_raw_autoencoder,
        action_autoencoder=action_autoencoder,
        train_generator=train_generator,
        eval_generator=eval_generator,
        discriminator=discriminator,
        obs_raw_normalizer=obs_raw_normalizer,
        obs_normalizer=obs_normalizer,
        action_normalizer=action_normalizer,
        reward_normalizer=reward_normalizer,
        env=env,
        vis_obs_raw_func=vis_obs_func,
        vis_action_func=vis_action_func,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        vis_dataset=vis_dataset,
        device=device,
        num_equiv_obs=num_equiv_obs,
        num_equiv_action=num_equiv_action,
        lie_dim=lie_dim,
        wandb_config=config,
        seed=seed,
        **symmetry_train_config,
    )

    trainer.train()


if __name__ == '__main__':
    main()
