"""Train and evaluate the behavior-cloning policies (EBC and BC).

Run from the repository root. Examples:

    python -m mirror.train_policy --exp robosuite_cube_drop_mirror --seed 1 --model discovered --group_order 16
    python -m mirror.train_policy --exp robosuite_cube_drop_mirror --seed 1 --model discovered --group_order 16 --eval
    python -m mirror.train_policy --exp robosuite_cube_drop_all --seed 1 --model exsym --group_order 16
    python -m mirror.train_policy --exp robosuite_cube_drop_all --seed 1 --model bc
"""

import argparse
import re
from copy import deepcopy
from pathlib import Path

from mirror.data.datasets import PolicyDataset, PolicyFeatureDataset
from mirror.envs import build_vec_env, load_env_spec
from mirror.networks.factory import (
    load_obs_autoencoder,
    load_obs_raw_autoencoder,
    load_action_autoencoder,
    load_generator,
)
from mirror.networks.normalizers import configure_latent_normalizers
from mirror.utils.config import (
    load_yaml_config,
    resolve_seed_path,
    select_train_dataset_config,
    get_debug_config,
)
from mirror.utils.runtime import setup_runtime
from mirror.policies.bc_trainer import BCTrainer, BCPolicy
from mirror.policies.frame_average import FrameAveragePolicy
from mirror.symmetry.extractors.discovered import ObsDiscoveredExtractor, ActionDiscoveredInverter
from mirror.symmetry.extractors.trivial import ObsTrivialExtractor, ActionTrivialInverter
from mirror.symmetry.extractors.exsym import ObsExSymExtractor, ActionExSymInverter
from mirror.policies.backbone import build_default_backbone


# bc: plain behavior cloning; discovered: frame averaging with a learned
# symmetry (MIRROR, SymGAN or LaLiGAN, chosen by --exp); exsym: frame averaging
# with the hand-designed image-rotation symmetry.
BC_MODEL_CHOICES = ("bc", "discovered", "exsym")
BC_RUN_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")

# Number of BC training steps. The last step is the checkpoint that --eval
# evaluates by default.
BC_TRAIN_STEPS = 300_000
BC_DEBUG_TRAIN_STEPS = 10


def get_bc_run_base_name(model: str, group_order: int) -> str:
    """Return the stable BC run name prefix for a model configuration."""
    if model == "bc":
        return "bc"
    return f"bc_{model}_c{group_order}"


def find_bc_checkpoint(exp_name: str, seed: int, run_base_name: str, step: int):
    """Find the newest BC run of an experiment/model/seed that saved ``step``.

    Runs are ``data/policy_models/<exp>/seed_<seed>_<run_base_name>_<timestamp>/<step>/policy.pt``.
    Only runs that saved the requested step count, so a newer debug or
    interrupted run never shadows a complete one.
    """
    checkpoint_dir = Path("data/policy_models") / exp_name
    run_prefix = f"seed_{seed}_{run_base_name}_"
    candidates = []
    steps_found = set()

    if checkpoint_dir.exists():
        for run_dir in checkpoint_dir.iterdir():
            if not run_dir.is_dir() or not run_dir.name.startswith(run_prefix):
                continue

            timestamp = run_dir.name[len(run_prefix):]
            if not BC_RUN_TIMESTAMP_RE.match(timestamp):
                continue

            for step_dir in run_dir.iterdir():
                if step_dir.name.isdigit() and (step_dir / "policy.pt").is_file():
                    steps_found.add(int(step_dir.name))

            checkpoint_path = run_dir / str(step) / "policy.pt"
            if checkpoint_path.is_file():
                candidates.append((timestamp, run_dir.name, checkpoint_path))

    if not candidates:
        example = checkpoint_dir / f"{run_prefix}<timestamp>" / str(step) / "policy.pt"
        found = (
            f" Saved steps of this exp/model/seed: {sorted(steps_found)}."
            if steps_found
            else " No checkpoint of this exp/model/seed exists; train it first."
        )
        raise FileNotFoundError(
            f"No BC run for exp={exp_name}, seed={seed}, run={run_base_name} saved step {step}. "
            f"Expected a file like {example}.{found}"
        )

    candidates.sort()
    _, checkpoint_run_name, checkpoint_path = candidates[-1]
    return checkpoint_path, checkpoint_run_name


def load_experiment_config(exp: str, model: str) -> dict:
    """Load ``configs/symmetry/<exp>.yaml``, or the data-collection config for bc and exsym."""
    symmetry_config = Path("configs/symmetry") / f"{exp}.yaml"
    if symmetry_config.is_file():
        return load_yaml_config(str(symmetry_config))

    if model == "discovered":
        raise FileNotFoundError(
            f"--model discovered needs a symmetry config, but {symmetry_config} does not exist. "
            "Use --exp robosuite_<task>_mirror, robosuite_<task>_symgan or robosuite_<task>_laligan."
        )

    data_config = Path("configs/data_collection") / f"{exp}.yaml"
    if data_config.is_file():
        return load_yaml_config(str(data_config))

    raise FileNotFoundError(
        f"No config for --exp {exp}: neither {symmetry_config} nor {data_config} exists. "
        "bc and exsym use --exp robosuite_<task>_all."
    )


def parse_args() -> argparse.Namespace:
    """Parse command line options for policy training."""
    parser = argparse.ArgumentParser(
        description=(
            "Train a behavior-cloning policy, or evaluate a trained one with --eval. "
            "Run from the repository root."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Experiment/config selection.
    experiment_args = parser.add_argument_group("experiment")
    experiment_args.add_argument(
        "--exp",
        type=str,
        required=True,
        metavar="NAME",
        help=(
            "Experiment name. --model discovered needs a symmetry config "
            "configs/symmetry/<NAME>.yaml: robosuite_<task>_mirror, _symgan or _laligan. "
            "bc and exsym use robosuite_<task>_all, which falls back to "
            "configs/data_collection/<NAME>.yaml."
        ),
    )
    experiment_args.add_argument(
        "--seed",
        type=int,
        required=True,
        metavar="INT",
        help=(
            "Random seed. It selects the seed_<INT> dataset and symmetry model, "
            "and seeds training and evaluation."
        ),
    )

    # Policy/model choices.
    model_args = parser.add_argument_group("model")
    model_args.add_argument(
        "--model",
        type=str,
        default="bc",
        choices=BC_MODEL_CHOICES,
        help=(
            "Policy: bc is plain behavior cloning; discovered is frame-averaged BC (EBC) "
            "with the symmetry learned for --exp; exsym is EBC with the hand-designed "
            "image-rotation symmetry."
        ),
    )
    model_args.add_argument(
        "--group_order",
        type=int,
        default=16,
        metavar="INT",
        help="Order n of the cyclic subgroup C_n used for frame averaging. Ignored by bc.",
    )

    # Runtime/evaluation controls.
    runtime_args = parser.add_argument_group("runtime")
    runtime_args.add_argument(
        "--num_envs",
        type=int,
        default=4,
        metavar="INT",
        help="Number of parallel environments used for policy evaluation.",
    )
    runtime_args.add_argument(
        "--debug",
        action="store_true",
        help=(
            f"Smoke-test settings: debug config, {BC_DEBUG_TRAIN_STEPS} training steps, "
            "training on the evaluation dataset, 20 evaluation episodes and 1 video."
        ),
    )
    runtime_args.add_argument(
        "--eval",
        action="store_true",
        help=(
            "Skip training. Load the newest run that saved --checkpoint_step, evaluate it "
            "(500 episodes, or 20 with --debug), record videos, and write "
            "evaluation_results/policy_models/<exp>/<policy>/seed_<seed>/<step>/success_rate.npz, "
            "where <policy> is bc, discovered_c<n> or exsym_c<n>."
        ),
    )
    runtime_args.add_argument(
        "--checkpoint_step",
        type=int,
        default=None,
        metavar="INT",
        help=(
            "With --eval: training step of the checkpoint to evaluate. None means the "
            f"final step, {BC_TRAIN_STEPS} ({BC_DEBUG_TRAIN_STEPS} with --debug)."
        ),
    )

    args = parser.parse_args()
    if args.checkpoint_step is not None and not args.eval:
        parser.error("--checkpoint_step only applies with --eval")
    return args


def main():
    """Run the script entry point."""
    # CLI and runtime setup.
    args = parse_args()

    # Load YAML config.
    config = load_experiment_config(args.exp, args.model)
    if args.debug:
        config = get_debug_config(config)

    # Set seed and device.
    seed, device = setup_runtime(config, args.seed)

    # Unpack config sections.
    basic_config = config["basic"]


    # Environments and learned representation models.


    # Build evaluation and visualization environments.
    env_config = config["env"]
    env_config["terminate_when_success"] = True
    obs_modes = env_config["observation_modes"]
    env_spec = load_env_spec(basic_config["env_spec"])
    eval_env = build_vec_env(env_spec, num_envs=args.num_envs, seed=seed, env_kwargs=env_config)

    # Use a separate render env so visualization can collect image frames.
    vis_env_kwargs = deepcopy(env_config)
    vis_env_kwargs["terminate_when_success"] = False
    vis_env = build_vec_env(env_spec, num_envs=1, seed=seed, env_kwargs=vis_env_kwargs, render=True)

    # Read spaces from the evaluation env, which shares the same task interface.
    obs_raw_space = eval_env.observation_space
    action_space = eval_env.action_space
    action_dim = action_space.shape[0]

    # Policy evaluation always enumerates a finite cyclic group C_n.
    eval_generator = load_generator(dict(group=f"c{args.group_order}", param=None))

    needs_latent_symmetry_modules = args.model == "discovered"
    if needs_latent_symmetry_modules:
        obs_raw_autoencoder = load_obs_raw_autoencoder(config, obs_space=obs_raw_space, load_checkpoint=True)
        obs_autoencoder = load_obs_autoencoder(config, obs_dim=obs_raw_autoencoder.latent_dim, load_checkpoint=True)
        action_autoencoder = load_action_autoencoder(config, action_dim=action_dim, load_checkpoint=True)

    # Build the raw-observation backbone.
    backbone = build_default_backbone(obs_raw_space, scales=(0.5,))


    # Model-specific feature extractors and action decoders.


    # data_obs_extractor builds the latent dataset; policy_obs_extractor is used
    # online during evaluation and visualization.
    if args.model == "discovered":
        print("Using Frame Average BC model")
        policy_obs_extractor = ObsDiscoveredExtractor(
            backbone=backbone,
            obs_raw_autoencoder=obs_raw_autoencoder,
            obs_autoencoder=obs_autoencoder,
            action_autoencoder=action_autoencoder,
            generator=eval_generator,
            lie_dim=basic_config["lie_dim"],
            num_equiv_obs=basic_config["num_equiv_obs"],
            device=device,
        )
        action_inverter = ActionDiscoveredInverter(
            action_autoencoder=action_autoencoder,
            generator=eval_generator,
            num_equiv_action=basic_config["num_equiv_action"],
            lie_dim=basic_config["lie_dim"],
        )
        data_obs_extractor = policy_obs_extractor
    elif args.model == "exsym":
        print("Using frame average BC model with the ExSym symmetry.")
        policy_obs_extractor = ObsExSymExtractor(
            backbone=backbone,
            generator=eval_generator,
            device=device,
        )
        data_obs_extractor = policy_obs_extractor
        action_inverter = ActionExSymInverter(
            generator=eval_generator,
        )
    elif args.model == "bc":
        print("Using plain BC model (no frame averaging)")
        policy_obs_extractor = ObsTrivialExtractor(
            backbone=backbone,
            device=device,
        )
        data_obs_extractor = policy_obs_extractor
        action_inverter = ActionTrivialInverter()
    else:
        raise ValueError(f"Unknown model type: {args.model}")


    # Dataset and normalization.


    # Get datasets. Eval-only runs only need the stats dataset for latent
    # normalizers; bc and exsym can skip dataset materialization entirely.
    needs_stats_dataset = needs_latent_symmetry_modules
    raw_dataset = None
    latent_dataset = None
    if not args.eval or needs_stats_dataset:
        train_dataset_config = select_train_dataset_config(
            config,
            args.debug,
            debug_message="Debug mode: using eval dataset for training",
        )

        raw_dataset = PolicyDataset(
            hdf5_path=resolve_seed_path(train_dataset_config["path"], seed),
            observation_modes=obs_modes,
            portion=train_dataset_config.get("portion", 1.0),
            preload=not args.eval,
        )

    # Normalizers must be configured before raw demonstrations are converted
    # into latent observations and actions.
    if needs_stats_dataset:
        configure_latent_normalizers(
            config=config,
            stats_dataset=raw_dataset,
            obs_modes=obs_modes,
            obs_raw_space=obs_raw_space,
            action_space=action_space,
            obs_raw_autoencoder=obs_raw_autoencoder,
            obs_autoencoder=obs_autoencoder,
            action_autoencoder=action_autoencoder,
        )

    # Build the policy feature dataset used by behavior cloning.
    if not args.eval:
        latent_dataset = PolicyFeatureDataset(
            policy_dataset=raw_dataset,
            obs_extractor=data_obs_extractor,
            action_constructor=None,
        )


    # Policy and trainer.


    # Build BC policy network.
    bc_net = FrameAveragePolicy(
        obs_feature_dim=backbone.out_dim,
        action_dim=action_dim,
        action_inverter=action_inverter,
    ).to(device)

    bc_policy = BCPolicy(network=bc_net, device=device)

    # Set up raw-observation visualizer.
    obs_raw_visualizer = env_spec.visualize_obs

    # Set up BC trainer.
    num_steps = BC_TRAIN_STEPS if not args.debug else BC_DEBUG_TRAIN_STEPS
    bc = BCTrainer(
        exp_name=args.exp,
        exp_model=args.model,
        eval_env=eval_env,
        vis_env=vis_env,
        dataset=latent_dataset,
        obs_group_feature_extractor=policy_obs_extractor,
        policy=bc_policy,
        loss_type="mse",
        batch_size=128,
        num_steps=num_steps,
        save_gap=10_000 if not args.debug else 10,
        num_eval=500 if not args.debug else 10,
        num_final_eval=500 if not args.debug else 20,
        num_vis=20 if not args.debug else 1,
        device=device,
        debug=args.debug,
        seed=seed,
        obs_visualizer=obs_raw_visualizer,
    )


    # Train BC policy.


    eval_tasks = eval_env.env_method("get_task_names")[0]

    run_name = get_bc_run_base_name(args.model, eval_generator.order)

    if args.eval:
        checkpoint_step = num_steps if args.checkpoint_step is None else args.checkpoint_step
        checkpoint_path, checkpoint_run_name = find_bc_checkpoint(
            exp_name=args.exp,
            seed=seed,
            run_base_name=run_name,
            step=checkpoint_step,
        )
        print(f"Eval mode: loading BC checkpoint {checkpoint_path}")
        bc.evaluate_checkpoint(
            run_base_name=run_name,
            run_name=checkpoint_run_name,
            checkpoint_path=str(checkpoint_path),
            checkpoint_step=checkpoint_step,
            eval_tasks=eval_tasks,
        )
        return

    bc.fit(
        run_name,
        eval_tasks=eval_tasks,
    )


if __name__ == '__main__':
    main()
