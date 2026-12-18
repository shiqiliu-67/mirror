"""Stage 1 of MIRROR: pretrain the observation feature autoencoder.

Example::

    python -m mirror.train_obs_feature --exp robosuite_drawer_open_all --seed 1

Needs the datasets of ``mirror.collect_data``. Checkpoints are written to
``data/obs_feature_models/<exp>/<obs_name>/seed_<seed>/<step>/``.
"""

import argparse
from typing import Any, Dict, Optional, Tuple

from mirror.networks.cnn_autoencoder import CNNAutoencoder
from mirror.symmetry.obs_feature_trainer import ObsFeatureTrainer
from mirror.data.datasets import ObsRawDataset
from mirror.envs import build_vec_env, load_env_spec
from mirror.networks.factory import load_obs_raw_autoencoder
from mirror.networks.normalizers import configure_single_obs_raw_normalizer
from mirror.utils.config import (
    load_yaml_config,
    resolve_seed_path,
    select_train_dataset_config,
    get_debug_config,
)
from mirror.utils.runtime import setup_runtime


def select_obs_raw_autoencoder(
    env_config: Dict[str, Any],
    obs_raw_autoencoder: Any,
    requested_name: Optional[str],
) -> Tuple[str, Any]:
    """Choose the observation autoencoder used for feature pretraining.

    Args:
        env_config: ``env`` section of the config.
        obs_raw_autoencoder: Autoencoder container with an ``autoencoders``
            mapping observation modes to autoencoders.
        requested_name: Observation mode given with ``--obs_name``, or
            ``None``.

    Returns:
        Tuple of the observation mode and its autoencoder.

    Raises:
        RuntimeError: If no trainable autoencoder is configured.
        ValueError: If ``requested_name`` is not a trainable autoencoder, or
            if it is ``None`` while several are configured.
    """
    obs_raw_autoencoder = obs_raw_autoencoder.autoencoders
    obs_mode = env_config["observation_modes"]

    # When the environment exposes a single observation mode, we can use it directly.
    if not isinstance(obs_mode, list):
        return obs_mode, obs_raw_autoencoder

    # Keep the trainable image autoencoders.
    autoencoder_candidates = {
        k: v
        for k, v in obs_raw_autoencoder.items()
        if isinstance(v, CNNAutoencoder)
    }
    if not autoencoder_candidates:
        raise RuntimeError("No observation auto-encoders available for pre-training.")

    valid_names = ", ".join(autoencoder_candidates)
    if requested_name is None:
        if len(autoencoder_candidates) > 1:
            raise ValueError(
                f"Several observation autoencoders are configured; choose one with --obs_name. "
                f"Valid values: {valid_names}."
            )
        selected = next(iter(autoencoder_candidates))
    elif requested_name in autoencoder_candidates:
        selected = requested_name
    else:
        raise ValueError(f"Unknown --obs_name '{requested_name}'. Valid values: {valid_names}.")
    return selected, autoencoder_candidates[selected]


def parse_args() -> argparse.Namespace:
    """Parse command line options for observation feature pretraining."""
    parser = argparse.ArgumentParser(
        description="Pretrain an observation feature autoencoder.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Experiment/config selection.
    experiment_args = parser.add_argument_group("experiment")
    experiment_args.add_argument(
        "--exp",
        type=str,
        required=True,
        metavar="NAME",
        help="Experiment config name under configs/data_collection, without the .yaml suffix.",
    )
    experiment_args.add_argument(
        "--seed",
        type=int,
        required=True,
        metavar="INT",
        help="Random seed. Also selects the seed_<seed> dataset and checkpoint folders.",
    )

    # Feature selection.
    feature_args = parser.add_argument_group("feature")
    feature_args.add_argument(
        "--obs_name",
        type=str,
        default=None,
        metavar="NAME",
        help=(
            "Observation mode to pretrain, e.g. agentview_image. Required only "
            "when several observation autoencoders are configured."
        ),
    )

    # Runtime controls.
    runtime_args = parser.add_argument_group("runtime")
    runtime_args.add_argument(
        "--debug",
        action="store_true",
        help="Quick smoke test: set num_steps to 1 and train on the eval dataset.",
    )
    return parser.parse_args()


def build_obs_raw_dataset(
    dataset_config: Dict[str, Any],
    obs_mode: str,
    seed: int,
    split_name: str,
) -> ObsRawDataset:
    """Build a dataset of raw observations for autoencoder training.

    Args:
        dataset_config: Dataset config with a ``path`` that may contain
            ``RANDOM_SEED``.
        obs_mode: Observation mode to load.
        seed: Random seed used to resolve the dataset path.
        split_name: Split name shown in the log, e.g. ``"Training"``.

    Returns:
        Dataset of raw observations.
    """
    print(f"------------------------ Construct {split_name} Dataset ------------------------")
    return ObsRawDataset(
        hdf5_path=resolve_seed_path(dataset_config["path"], seed),
        observation_mode=obs_mode,
        preprocess_data_func=None,
        preprocess_target_func=None,
        portion=1.0,
    )


def main() -> None:
    """Pretrain the observation autoencoder for one experiment and seed."""
    args = parse_args()
    config = load_yaml_config(f"configs/data_collection/{args.exp}.yaml")

    if args.debug:
        config = get_debug_config(config)

    seed, device = setup_runtime(config, args.seed)

    basic_config = config["basic"]
    obs_feature_config = config["obs_feature_train"]

    env_config = config["env"]
    env_spec = load_env_spec(basic_config["env_spec"])
    env = build_vec_env(env_spec, seed=seed, num_envs=1, env_kwargs=env_config)
    obs_raw_autoencoder = load_obs_raw_autoencoder(config, obs_space=env.observation_space)

    train_obs_mode, train_obs_raw_autoencoder = select_obs_raw_autoencoder(
        env_config,
        obs_raw_autoencoder,
        args.obs_name,
    )

    eval_dataset_config = config["eval_dataset"]
    train_dataset_config = select_train_dataset_config(
        config,
        args.debug,
        debug_message="-------- DEBUG MODE: Using eval dataset for training --------",
    )

    train_dataset = build_obs_raw_dataset(
        dataset_config=train_dataset_config,
        obs_mode=train_obs_mode,
        seed=seed,
        split_name="Training",
    )
    eval_dataset = build_obs_raw_dataset(
        dataset_config=eval_dataset_config,
        obs_mode=train_obs_mode,
        seed=seed,
        split_name="Evaluation",
    )
    obs_raw_normalizer = configure_single_obs_raw_normalizer(
        config=config,
        observation_space=env.observation_space,
        obs_mode=train_obs_mode,
        obs_raw_autoencoder=obs_raw_autoencoder,
        stats_dataset=train_dataset,
    )

    trainer = ObsFeatureTrainer(
        exp_name=args.exp,
        obs_mode=train_obs_mode,
        obs_raw_autoencoder=train_obs_raw_autoencoder,
        obs_raw_normalizer=obs_raw_normalizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        vis_obs_raw_func=env_spec.visualize_obs,
        device=device,
        wandb_config=config,
        seed=seed,
        **obs_feature_config[train_obs_mode],
    )
    trainer.train()


if __name__ == "__main__":
    main()
