"""Collect demonstration datasets with the scripted behavior policy of a task.

Example::

    python -m mirror.collect_data --exp robosuite_drawer_open_all --seed 1

Writes ``data/datasets/<exp>/seed_<seed>/eval.hdf5`` and ``train.hdf5`` with
about ``eval_dataset_size`` and ``train_dataset_size`` environment steps (from
the config), split across the parallel environments.
"""

import argparse
from copy import deepcopy

from mirror.data.collector import DataCollector
from mirror.envs import build_behavior_policy, build_vec_env, load_env_spec
from mirror.utils.config import load_yaml_config
from mirror.utils.runtime import setup_runtime



def parse_args() -> argparse.Namespace:
    """Parse command line options for demonstration data collection."""
    parser = argparse.ArgumentParser(
        description="Collect and post-process demonstration datasets with a behavior policy.",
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
        help="Random seed. The datasets are written to a seed_<seed> folder.",
    )

    # Collection controls.
    collection_args = parser.add_argument_group("collection")
    collection_args.add_argument(
        "--num_envs",
        type=int,
        default=8,
        metavar="INT",
        help="Number of parallel environments used for rollout collection.",
    )

    # Runtime controls.
    runtime_args = parser.add_argument_group("runtime")
    runtime_args.add_argument(
        "--debug",
        action="store_true",
        help="Quick smoke test: collect 1000 eval and 1000 train environment steps.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """Check the command line options.

    Args:
        args: Parsed command line arguments.

    Raises:
        ValueError: If the experiment name contains ``_state``.
    """
    # Collected datasets are saved under the observation-based experiment name.
    if "_state" in args.exp:
        raise ValueError("Do not use _state in the exp name for data collection")


def load_configs(exp_name):
    """Load the data-collection config and the behavior policy config it names.

    Args:
        exp_name: Config name under ``configs/data_collection``.

    Returns:
        Tuple of the data-collection config and the behavior policy config.
    """
    config = load_yaml_config(f"configs/data_collection/{exp_name}.yaml")
    behavior_policy_config = load_yaml_config(config["behavior_policy_config"])
    return config, behavior_policy_config


def collect_datasets(args, env, collector, behavior_policy, basic_config):
    """Collect and post-process the evaluation and training datasets.

    Args:
        args: Parsed command line arguments.
        env: Vectorized environment used for the rollouts.
        collector: Data collector that writes the HDF5 files.
        behavior_policy: Scripted policy that chooses the actions.
        basic_config: ``basic`` section of the config, with the dataset sizes.
    """
    # Use one timestamp for both eval/train outputs so they stay grouped together.
    collector.set_timestamp()

    # Save the original training task distribution so we can restore it after eval.
    train_task_names = env.env_method("get_task_names")
    train_task_weights = env.env_method("get_task_weights")

    # Evaluation uses the same task list as training; the two are set separately
    # so that they could differ.
    eval_task_names = deepcopy(train_task_names)
    eval_task_weights = deepcopy(train_task_weights)

    env.env_method("set_task_names", eval_task_names[0])
    env.env_method("set_task_weights", eval_task_weights[0])
    eval_task_names = env.env_method("get_task_names")
    eval_task_weights = env.env_method("get_task_weights")
    print("Evaluation task names:", eval_task_names[0])
    print("Evaluation task weights:", eval_task_weights[0])

    # Dataset sizes are global transition-count targets. collector.collect expects
    # per-env rollout length, so divide by the number of parallel envs.
    eval_steps = 1000 if args.debug else basic_config["eval_dataset_size"]
    eval_path = collector.collect(
        num_steps=eval_steps // max(1, args.num_envs),
        policy=behavior_policy,
        prefix="eval",
    )
    collector.process(eval_path)

    env.env_method("set_task_names", train_task_names[0])
    env.env_method("set_task_weights", train_task_weights[0])
    current_train_task_names = env.env_method("get_task_names")
    current_train_task_weights = env.env_method("get_task_weights")
    print("Training task names:", current_train_task_names[0])
    print("Training task weights:", current_train_task_weights[0])

    # Training typically collects more data than evaluation.
    train_steps = 1000 if args.debug else basic_config["train_dataset_size"]
    train_path = collector.collect(
        num_steps=train_steps // max(1, args.num_envs),
        policy=behavior_policy,
        prefix="train",
    )
    collector.process(train_path)


def main():
    """Collect the datasets for one experiment and seed."""
    args = parse_args()
    validate_args(args)

    # Data-collection config references the behavior policy config used to drive rollouts.
    config, behavior_policy_config = load_configs(args.exp)
    seed, device = setup_runtime(config, args.seed)

    basic_config = config["basic"]
    env_config = config["env"]
    env_spec = load_env_spec(basic_config["env_spec"])

    # Build the scripted policy first so we can later roll it out in the collection env.
    behavior_policy = build_behavior_policy(
        num_envs=args.num_envs,
        config=behavior_policy_config,
    )

    # The collector may need observations that the policy itself does not use, so
    # merge both sets before creating the rollout env.
    behavior_obs_modes = behavior_policy_config["env"]["observation_modes"]
    # Also store the environment's ground-truth observations (for example the
    # task yaw angle) as auxiliary metadata for later symmetry processing.
    collect_obs_modes = config["env"]["observation_modes"] + list(env_spec.ground_truth_observation_modes)
    total_obs_modes = list(set(behavior_obs_modes) | set(collect_obs_modes))
    env_config["observation_modes"] = total_obs_modes

    # This env is used for actual rollout collection.
    env = build_vec_env(
        env_spec,
        num_envs=args.num_envs,
        seed=seed,
        env_kwargs=env_config,
    )

    # The collector decides what observations to save from each rollout.
    collector = DataCollector(
        exp_name=args.exp,
        env=env,
        observation_modes=collect_obs_modes,
        device=device,
        seed=seed,
    )

    collect_datasets(args, env, collector, behavior_policy, basic_config)


if __name__ == "__main__":
    main()
