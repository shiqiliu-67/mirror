"""YAML configs: loading with inheritance, debug overrides and path templates."""

import os
from collections.abc import Mapping
from typing import Any, Dict, Optional

import yaml


def update_dict(d, u):
    """Recursively merge one mapping into another.

    A mapping in ``u`` is merged key by key into the matching entry of ``d``.
    If that entry is missing or is not a mapping (for example an empty YAML
    section, which loads as ``None``), it is replaced by the merged mapping.

    Args:
        d: Base mapping to update in place.
        u: Mapping containing overriding values.

    Returns:
        Updated mapping ``d``.
    """
    for k, v in u.items():
        if isinstance(v, Mapping):
            base = d.get(k)
            d[k] = update_dict(base if isinstance(base, Mapping) else {}, v)
        else:
            d[k] = v
    return d


def load_yaml_config(path):
    """Load a YAML config and recursively apply inherited overrides.

    Args:
        path: Filesystem path.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    # Check if file exists.
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if "inherit" in config:
        inherit_path = config["inherit"]
        config.pop("inherit")
        inherited_config = load_yaml_config(inherit_path)
        config = update_dict(inherited_config, config)
    else:
        return config

    return config


def save_yaml_config(config, path):
    """Save a configuration dictionary as YAML.

    Args:
        config: Configuration dictionary.
        path: Destination filesystem path.
    """
    with open(path, "w") as f:
        yaml.dump(config, f)


def get_debug_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Mutate a training config for a fast smoke-test run.

    Args:
        config: Configuration dictionary to modify.

    Returns:
        The same configuration dictionary with debug-friendly step and
        checkpoint values.
    """
    config["basic"]["obs_feature_checkpoint"] = 0
    config["basic"]["symmetry_checkpoint"] = 0
    config["symmetry_train"]["num_steps"] = 1
    for obs_mode in config["obs_feature_train"]:
        config["obs_feature_train"][obs_mode]["num_steps"] = 1
    return config


def resolve_seed_path(path_template: str, seed: int) -> str:
    """Resolve a ``RANDOM_SEED`` placeholder in a path template.

    Args:
        path_template: Path containing the ``RANDOM_SEED`` token.
        seed: Random seed.

    Returns:
        Path with the seed token replaced by ``seed_{seed}``.
    """
    return path_template.replace("RANDOM_SEED", f"seed_{seed}")


def resolve_checkpoint_path(path_template: str, checkpoint_step: int) -> str:
    """Resolve a ``CHECKPOINT_STEP`` placeholder in a path template.

    Args:
        path_template: Path containing the ``CHECKPOINT_STEP`` token.
        checkpoint_step: Checkpoint step.

    Returns:
        Path with the checkpoint token replaced.
    """
    return path_template.replace("CHECKPOINT_STEP", f"{checkpoint_step}")


def resolve_seed_checkpoint_path(path_template: str, seed: int, checkpoint_step: int) -> str:
    """Resolve seed and checkpoint placeholders in a path template.

    Args:
        path_template: Path containing ``RANDOM_SEED`` and ``CHECKPOINT_STEP``
            tokens.
        seed: Random seed.
        checkpoint_step: Checkpoint step.

    Returns:
        Path with both placeholders replaced.
    """
    path = path_template.replace("RANDOM_SEED", f"seed_{seed}")
    path = path.replace("CHECKPOINT_STEP", f"{checkpoint_step}")
    return path


def select_train_dataset_config(
    config: Dict[str, Any],
    debug: bool,
    debug_message: Optional[str] = None,
) -> Dict[str, Any]:
    """Select the dataset configuration used for training.

    Args:
        config: Configuration dictionary.
        debug: Whether to use the evaluation dataset as a small debug set.
        debug_message: Optional message to print when debug mode is active.

    Returns:
        Training dataset configuration, or evaluation dataset configuration in
        debug mode.
    """
    if debug:
        if debug_message is not None:
            print(debug_message)
        return config["eval_dataset"]
    return config["train_dataset"]
