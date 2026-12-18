"""Add the features of the pretrained observation autoencoder to the datasets.

Example::

    python -m mirror.add_obs_feature --exp robosuite_drawer_open_all --seed 1

Encodes the raw observations of the train and eval datasets with the stage 1
checkpoint and stores them as ``obs_feature@<modes>`` in the same HDF5 files.
"""

import argparse
from typing import Any, Dict

import torch

from mirror.networks.utils import freeze_network
from mirror.data.collector import DataCollector
from mirror.data.datasets import BaseDataset
from mirror.envs import build_vec_env, load_env_spec
from mirror.networks.factory import load_obs_raw_autoencoder
from mirror.networks.normalizers import configure_obs_raw_normalizers
from mirror.utils.config import load_yaml_config, resolve_seed_path, get_debug_config
from mirror.utils.runtime import setup_runtime


def parse_args() -> argparse.Namespace:
    """Parse command line options for adding observation features to datasets."""
    parser = argparse.ArgumentParser(
        description="Add pretrained raw-observation features to collected datasets.",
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
        help="Random seed. Selects the seed_<seed> dataset and checkpoint folders.",
    )

    # Runtime controls.
    runtime_args = parser.add_argument_group("runtime")
    runtime_args.add_argument(
        "--debug",
        action="store_true",
        help="Quick smoke test: use the step-0 checkpoint written by mirror.train_obs_feature --debug.",
    )
    return parser.parse_args()


def build_base_dataset(dataset_config: Dict[str, Any], seed: int) -> BaseDataset:
    """Open a dataset to read its stored statistics.

    Args:
        dataset_config: Dataset config with a ``path`` that may contain
            ``RANDOM_SEED``.
        seed: Random seed used to resolve the dataset path.

    Returns:
        Dataset for the resolved path.
    """
    return BaseDataset(resolve_seed_path(dataset_config["path"], seed))


def add_obs_features(exp_name: str, config: Dict[str, Any], device: torch.device, seed: int) -> None:
    """Encode the raw observations of the train and eval datasets.

    The features are written as ``obs_feature@<modes>`` into the HDF5 files, together
    with their statistics.

    Args:
        exp_name: Config name under ``configs/data_collection``.
        config: Configuration dictionary.
        device: Torch device used for tensors and modules.
        seed: Random seed used to resolve dataset and checkpoint paths.
    """
    basic_config = config["basic"]
    env_config = config["env"]

    env = build_vec_env(load_env_spec(basic_config["env_spec"]), num_envs=1, seed=seed, env_kwargs=env_config)
    collector = DataCollector(
        exp_name=exp_name,
        env=env,
        observation_modes=env_config["observation_modes"],
        device=device,
        seed=seed,
    )

    train_dataset_config = config["train_dataset"]
    eval_dataset_config = config["eval_dataset"]
    train_dataset = build_base_dataset(train_dataset_config, seed)

    obs_space = env.observation_space
    obs_modes = env_config["observation_modes"]

    # Only load the observation branches that will be augmented into the datasets.
    obs_space = {key: obs_space[key] for key in obs_modes}
    obs_raw_autoencoder = load_obs_raw_autoencoder(config, obs_space=obs_space, load_checkpoint=True)
    configure_obs_raw_normalizers(
        config=config,
        observation_space=env.observation_space,
        obs_modes=obs_modes,
        stats_dataset=train_dataset,
        obs_raw_autoencoder=obs_raw_autoencoder,
    )

    # Feature extraction is inference-only here, so freeze weights before passing the model around.
    freeze_network(obs_raw_autoencoder)

    key_x = [f"obs_raw@{m}" for m in obs_modes]
    key_feature = f"obs_feature@{'+'.join(obs_modes)}"
    name_dict = {f"obs_raw@{m}": m for m in obs_modes}

    for dataset_config in [train_dataset_config, eval_dataset_config]:
        collector.add_features(
            file_path=resolve_seed_path(dataset_config["path"], seed),
            autoencoder=obs_raw_autoencoder,
            key_x=key_x,
            key_feature=key_feature,
            name_dict=name_dict,
        )


def main() -> None:
    """Add observation features to the datasets of one experiment and seed."""
    args = parse_args()
    config = load_yaml_config(f"configs/data_collection/{args.exp}.yaml")

    if args.debug:
        config = get_debug_config(config)

    seed, device = setup_runtime(config, args.seed)

    add_obs_features(
        exp_name=args.exp,
        config=config,
        device=device,
        seed=seed,
    )


if __name__ == "__main__":
    main()
