"""Set up the input normalizers of the networks from dataset statistics."""

from typing import Any, Dict, Iterable, Optional

import gymnasium as gym

from mirror.networks.factory import load_action_normalizer, load_obs_normalizer, load_obs_raw_normalizer


def get_space_range(space):
    """Return lower and upper bounds for a Gymnasium space.

    Args:
        space: Gymnasium box or nested dictionary space.

    Returns:
        Pair of lower and upper bounds, preserving dictionary structure.

    Raises:
        NotImplementedError: If a box shape is not supported.
    """
    # If space is a Dict, get the range for each key.
    if isinstance(space, gym.spaces.Dict):
        low = {}
        high = {}
        for k, v in space.spaces.items():
            low[k], high[k] = get_space_range(v)
        return low, high
    else:
        low, high = space.low, space.high
        if len(low.shape) == 1:
            # Vector.
            pass
        elif len(low.shape) == 3:
            # Image with shape (C,H,W)
            low = low.min(axis=(1,2))
            high = high.max(axis=(1,2))
        else:
            raise NotImplementedError(f"Space with shape {low.shape} not supported.")
    return low, high


def configure_obs_raw_normalizers(
    config: Dict[str, Any],
    observation_space: Any,
    obs_modes: Iterable[str],
    stats_dataset: Any,
    obs_raw_autoencoder: Optional[Any] = None,
) -> Dict[str, Any]:
    """Configure raw-observation normalizers from dataset statistics.

    Args:
        config: Configuration dictionary.
        observation_space: Environment observation space.
        obs_modes: Observation modes to configure.
        stats_dataset: Dataset object that exposes saved statistics.
        obs_raw_autoencoder: Optional autoencoder that should receive the normalizers.

    Returns:
        Mapping from observation mode to configured normalizer.
    """
    obs_raw_normalizers = load_obs_raw_normalizer(config, obs_space=observation_space)
    for obs_mode in obs_modes:
        obs_lb, obs_ub = get_space_range(observation_space[obs_mode])
        obs_raw_normalizer = obs_raw_normalizers[obs_mode]
        obs_raw_normalizer.set_global_x_stats(*stats_dataset.get_stats(f"obs_raw@{obs_mode}"))
        obs_raw_normalizer.set_global_x_range(x_lb=obs_lb, x_ub=obs_ub)
        if obs_raw_autoencoder is not None:
            obs_raw_autoencoder.set_normalizer(obs_mode, obs_raw_normalizer)
    return obs_raw_normalizers


def configure_single_obs_raw_normalizer(
    config: Dict[str, Any],
    observation_space: Any,
    obs_mode: str,
    stats_dataset: Any,
    obs_raw_autoencoder: Optional[Any] = None,
) -> Any:
    """Configure and return one raw-observation normalizer.

    Args:
        config: Configuration dictionary.
        observation_space: Environment observation space.
        obs_mode: Observation mode to configure.
        stats_dataset: Dataset object that exposes saved statistics.
        obs_raw_autoencoder: Optional autoencoder that should receive the normalizer.

    Returns:
        Configured normalizer for ``obs_mode``.
    """
    obs_raw_normalizers = configure_obs_raw_normalizers(
        config=config,
        observation_space=observation_space,
        obs_modes=[obs_mode],
        stats_dataset=stats_dataset,
        obs_raw_autoencoder=obs_raw_autoencoder,
    )
    return obs_raw_normalizers[obs_mode]


def configure_latent_normalizers(
    config: Dict[str, Any],
    stats_dataset: Any,
    obs_modes: Iterable[str],
    obs_raw_space: Any,
    action_space: Any,
    obs_raw_autoencoder: Any,
    obs_autoencoder: Any,
    action_autoencoder: Any,
) -> tuple[Any, Any, Dict[str, Any]]:
    """Configure latent observation, action, and raw-observation normalizers.

    Args:
        config: Configuration dictionary.
        stats_dataset: Dataset object that exposes saved statistics.
        obs_modes: Observation modes used to form the latent observation key.
        obs_raw_space: Raw observation space from the environment.
        action_space: Environment action space.
        obs_raw_autoencoder: Raw-observation autoencoder.
        obs_autoencoder: Latent observation autoencoder.
        action_autoencoder: Action autoencoder.

    Returns:
        Tuple of observation normalizer, action normalizer, and raw-observation
        normalizers.
    """
    obs_normalizer = load_obs_normalizer(config, obs_dim=obs_raw_autoencoder.latent_dim)
    action_normalizer = load_action_normalizer(config, action_dim=action_space.shape[0])
    obs_raw_normalizers = configure_obs_raw_normalizers(
        config=config,
        observation_space=obs_raw_space,
        obs_modes=obs_modes,
        stats_dataset=stats_dataset,
        obs_raw_autoencoder=obs_raw_autoencoder,
    )

    obs_autoencoder.set_normalizer(obs_normalizer)
    action_autoencoder.set_normalizer(action_normalizer)

    obs_normalizer.set_global_x_stats(*stats_dataset.get_stats(f"obs_feature@{'+'.join(obs_modes)}"))
    action_lb, action_ub = get_space_range(action_space)
    action_normalizer.set_global_x_stats(*stats_dataset.get_stats("action"))
    action_normalizer.set_global_x_range(x_lb=action_lb, x_ub=action_ub)
    return obs_normalizer, action_normalizer, obs_raw_normalizers
