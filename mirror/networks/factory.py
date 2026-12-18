"""Build networks, normalizers, and groups from a config, optionally loading checkpoints.

Every builder places its module on ``config["device"]`` (default ``"cuda"``),
or on the CPU when CUDA is unavailable.
"""

import torch
from copy import deepcopy

from mirror.networks.discriminator import SymmetryDiscriminator
from mirror.networks.group_generator import SO2Group, CyclicGroup
from mirror.networks.cnn_autoencoder import CNNAutoencoder
from mirror.networks.mlp_autoencoder import MLPAutoencoder
from mirror.networks.dict_autoencoder import DictAutoencoder
from mirror.networks.blocks import Normalizer

from mirror.utils.config import resolve_seed_checkpoint_path


def _get_latent_dim(basic_config, num_equiv_key, num_invar_key):
    """Return ``lie_dim * num_equiv + num_invar`` for the given ``basic`` config keys."""
    return basic_config["lie_dim"] * basic_config[num_equiv_key] + basic_config[num_invar_key]


def _load_state_dict(module, checkpoint_path, device):
    """Load a saved state dict into ``module``, mapping tensors to ``device``."""
    module.load_state_dict(torch.load(checkpoint_path, map_location=device))


def _build_obs_raw_autoencoder(obs_mode, obs_shape, autoencoder_config, device):
    """Build the raw-observation autoencoder of one observation mode.

    Args:
        obs_mode: Observation mode; also the name of the autoencoder.
        obs_shape: Shape of the observation.
        autoencoder_config: ``obs_raw_autoencoder`` config entry of the mode. ``type`` must be
            ``"cnn"``; the other keys are passed to the constructor.
        device: Torch device used for tensors and modules.

    Returns:
        Autoencoder on ``device``.

    Raises:
        ValueError: If ``type`` is not ``"cnn"``.
    """
    model_type = autoencoder_config["type"]
    model_kwargs = {key: value for key, value in autoencoder_config.items() if key != "type"}

    if model_type == "cnn":
        return CNNAutoencoder(
            name=obs_mode,
            in_shape=obs_shape,
            **model_kwargs,
        ).to(device)
    raise ValueError(f"Unknown obs raw autoencoder type: {model_type}")


def load_action_autoencoder(config, action_dim, load_checkpoint=False):
    """Build the action autoencoder of the symmetry model.

    Args:
        config: Configuration dictionary.
        action_dim: Dimension of the action vector.
        load_checkpoint: Whether to load ``action_autoencoder.pt`` from the
            ``symmetry_model`` folder at ``symmetry_checkpoint``.
    """
    print("------------------------ Loading Action Autoencoder ------------------------")
    config = deepcopy(config)
    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    # Unpack & compute dims.
    basic_config = config["basic"]
    action_autoencoder_config = config["action_autoencoder"]
    action_latent_dim = _get_latent_dim(basic_config, "num_equiv_action", "num_invar_action")

    action_autoencoder = MLPAutoencoder(
        name="action",
        in_dim=action_dim,
        latent_dim=action_latent_dim,
        **action_autoencoder_config
    ).to(device)

    # Load the trained symmetry model.
    if load_checkpoint:
        model_dir = basic_config["symmetry_model"]
        seed = config["seed"]
        checkpoint = basic_config["symmetry_checkpoint"]
        checkpoint_path = resolve_seed_checkpoint_path(f"{model_dir}/action_autoencoder.pt", seed, checkpoint)
        _load_state_dict(action_autoencoder, checkpoint_path, device)

    return action_autoencoder


def load_action_normalizer(config, action_dim):
    """Build the action normalizer from ``config["action_normalizer"]``.

    Args:
        config: Configuration dictionary.
        action_dim: Dimension of the action vector.

    Returns:
        Normalizer whose statistics still have to be set.
    """
    print("------------------------ Loading Action Normalizer ------------------------")
    config = deepcopy(config)
    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    normalizer_config = config["action_normalizer"]
    return Normalizer(
        name="Action Normalizer",
        x_shape=(action_dim,),
        method=normalizer_config["method"],
        squash=normalizer_config["squash"],
        axis=-1,
    ).to(device)


def load_obs_normalizer(config, obs_dim):
    """Build the observation-feature normalizer from ``config["obs_normalizer"]``.

    Args:
        config: Configuration dictionary.
        obs_dim: Dimension of the observation feature.

    Returns:
        Normalizer whose statistics still have to be set.
    """
    print("------------------------ Loading Obs Normalizer ------------------------")
    config = deepcopy(config)
    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    normalizer_config = config["obs_normalizer"]
    return Normalizer(
        name="Observation Normalizer",
        x_shape=(obs_dim,),
        method=normalizer_config["method"],
        squash=normalizer_config["squash"],
        axis=-1,
    ).to(device)


def load_obs_raw_normalizer(config, obs_space):
    """Build one raw-observation normalizer per observation mode.

    Args:
        config: Configuration dictionary with an ``obs_raw_normalizer`` entry
            per mode.
        obs_space: Mapping from observation mode to Gym space.

    Returns:
        Mapping from observation mode to a normalizer whose statistics still
        have to be set.

    Raises:
        ValueError: If an observation is neither a vector nor an image.
    """
    print("------------------------ Loading Obs Raw Normalizer ------------------------")
    config = deepcopy(config)
    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    # Build normalizer for raw observations.
    obs_raw_normalizer = {}
    for obs_mode in obs_space:
        normalizer_config = config["obs_raw_normalizer"][obs_mode]
        obs_shape = obs_space[obs_mode].shape
        if len(obs_shape) == 1:
            axis = -1
        elif len(obs_shape) == 3:
            # Channel-first image observations should normalize across channels.
            axis = -3
        else:
            raise ValueError(f"Unsupported observation shape: {obs_shape}")

        obs_raw_normalizer[obs_mode] = Normalizer(
            name=f"{obs_mode} Raw Normalizer",
            x_shape=obs_shape,
            method=normalizer_config["method"],
            squash=normalizer_config["squash"],
            axis=axis,
        ).to(device)

    return obs_raw_normalizer


def load_reward_normalizer(config, reward_dim):
    """Build the reward normalizer from ``config["reward_normalizer"]``.

    Args:
        config: Configuration dictionary.
        reward_dim: Length of the reward vector.

    Returns:
        Normalizer whose statistics still have to be set.
    """
    print("------------------------ Loading Reward Normalizer ------------------------")
    config = deepcopy(config)
    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    normalizer_config = config["reward_normalizer"]
    return Normalizer(
        name="Reward Normalizer",
        x_shape=(reward_dim,),
        method=normalizer_config["method"],
        squash=normalizer_config["squash"],
        axis=-1,
    ).to(device)


def load_obs_autoencoder(config, obs_dim, load_checkpoint=False):
    """Build the observation-feature autoencoder of the symmetry model.

    Args:
        config: Configuration dictionary.
        obs_dim: Dimension of the observation feature.
        load_checkpoint: Whether to load ``obs_autoencoder.pt`` from the
            ``symmetry_model`` folder at ``symmetry_checkpoint``.

    Returns:
        Observation-feature autoencoder.
    """
    print("------------------------ Loading Obs Autoencoder ------------------------")
    config = deepcopy(config)
    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    # Unpack & compute dims.
    basic_config = config["basic"]
    obs_autoencoder_config = config["obs_autoencoder"]
    obs_latent_dim = _get_latent_dim(basic_config, "num_equiv_obs", "num_invar_obs")

    obs_autoencoder = MLPAutoencoder(
        name="observation",
        in_dim=obs_dim,
        latent_dim=obs_latent_dim,
        **obs_autoencoder_config
    ).to(device)

    # Load the trained symmetry model.
    if load_checkpoint:
        model_dir = basic_config["symmetry_model"]
        seed = config["seed"]
        checkpoint = basic_config["symmetry_checkpoint"]
        checkpoint_path = resolve_seed_checkpoint_path(f"{model_dir}/obs_autoencoder.pt", seed, checkpoint)
        _load_state_dict(obs_autoencoder, checkpoint_path, device)
    return obs_autoencoder


def load_generator(group_config):
    """Build the symmetry group named in a ``group_train`` or ``group_eval`` config.

    Args:
        group_config: Mapping with ``group`` (``"so2"`` or ``"c<n>"`` for the
            cyclic group of order ``n``) and ``param`` (keyword arguments for
            the group, or ``None``).

    Returns:
        Group module.

    Raises:
        ValueError: If the group name is unknown.
    """
    print("------------------------ Loading Generator ------------------------")
    group_config = deepcopy(group_config)
    group = group_config["group"].lower()
    param = group_config["param"] or {}

    if group == "so2":
        return SO2Group(**param)
    if group.startswith("c"):
        return CyclicGroup(n=int(group[1:]), **param)
    raise ValueError(f"Unknown group type: {group}")


def load_obs_raw_autoencoder(config, obs_space, load_checkpoint=False):
    """Build the raw-observation autoencoders (stage 1) of all observation modes.

    Args:
        config: Configuration dictionary.
        obs_space: Mapping from observation mode to Gym space.
        load_checkpoint: Whether to load ``obs_raw_autoencoder.pt`` from
            the ``obs_feature_model`` folder of each mode at
            ``obs_feature_checkpoint``.

    Returns:
        :class:`DictAutoencoder` of the autoencoders.
    """
    print("------------------------ Loading Obs Raw Autoencoder ------------------------")
    config = deepcopy(config)
    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    basic_config = config["basic"]

    autoencoders = {}
    for obs_mode in obs_space:
        model = _build_obs_raw_autoencoder(
            obs_mode=obs_mode,
            obs_shape=obs_space[obs_mode].shape,
            autoencoder_config=config["obs_raw_autoencoder"][obs_mode],
            device=device,
        )

        if load_checkpoint:
            model_dir = basic_config["obs_feature_model"][obs_mode]
            seed = config["seed"]
            checkpoint = basic_config["obs_feature_checkpoint"]
            checkpoint_path = resolve_seed_checkpoint_path(f"{model_dir}/obs_raw_autoencoder.pt", seed, checkpoint)
            _load_state_dict(model, checkpoint_path, device)

        autoencoders[obs_mode] = model

    return DictAutoencoder(autoencoders)


def load_symmetry_discriminator(
    config,
    obs_raw_space,
    obs_dim,
    action_dim,
    reward_dim,
    load_checkpoint=False
):
    """Build the transition discriminator of the symmetry model.

    Args:
        config: Configuration dictionary. The optional
            ``symmetry_discriminator`` section is passed to the
            constructor.
        obs_raw_space: Raw observation space.
        obs_dim: Dimension of the observation feature.
        action_dim: Dimension of the action vector.
        reward_dim: Length of the reward vector.
        load_checkpoint: Whether to load ``discriminator.pt`` from the
            ``symmetry_model`` folder.
    """
    print("------------------------ Loading Symmetry Discriminator ------------------------")
    config = deepcopy(config)
    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    # Unpack config sections.
    basic_config = config["basic"]
    discriminator_config = config["symmetry_discriminator"]
    discriminator_config = {} if discriminator_config is None else discriminator_config

    discriminator = SymmetryDiscriminator(
        obs_raw_space=obs_raw_space,
        obs_dim=obs_dim,
        action_dim=action_dim,
        reward_dim=reward_dim,
        **discriminator_config
    )

    if load_checkpoint:
        model_dir = basic_config["symmetry_model"]
        discriminator_model_path = f"{model_dir}/discriminator.pt"
        _load_state_dict(discriminator, discriminator_model_path, device)

    return discriminator
