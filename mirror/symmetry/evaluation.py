"""Transform an evaluation dataset by every group element, for ``mirror.eval_symmetry``.

Each builder runs the observation and action modules of a symmetry over an
:class:`mirror.data.datasets.SymmetryEvalDataset` and returns NumPy arrays.
Transformed entries are keyed ``obs_feature_{i}`` and ``action_{i}`` for group
element ``i`` (``_{i}_{j}`` for pairs of elements).
"""

import numpy as np
import torch
from tqdm import tqdm
from mirror.utils.tensor import to_numpy, to_tensor


@torch.inference_mode()
def build_invariance_evaluation_dataset(
    eval_dataset,
    obs_extractor: torch.nn.Module,
    action_constructor: torch.nn.Module,
    generator: torch.nn.Module,
    device=None,
    batch_size: int = 256,
    num_workers: int = 0,
    verbose: bool = True,
):
    """Transform every transition by every group element ``g``.

    Args:
        eval_dataset: Dataset of raw transitions.
        obs_extractor: Module that maps raw observations to features for the
            identity (``obs_feature``) and every group element.
        action_constructor: Module that maps actions to their transforms (``action``
            and ``action_{i}``).
        generator: Finite group whose ``order`` sets the number of elements.
        device: Torch device used for tensors and modules.
        batch_size: Batch size for the data loader.
        num_workers: Number of data loader workers.
        verbose: Whether to print the array shapes.

    Returns:
        Dictionary with the untransformed ``obs_feature``, ``obs_next_feature`` and
        ``action``, the ``rewards`` and ``task_yaw_angles`` (zeros if the dataset
        has no yaw angle), and the transformed ``g_obs_feature``,
        ``g_obs_next_feature`` and ``g_action`` (dictionaries keyed by element).
    """
    dataloader = torch.utils.data.DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )

    # Pre-create one list per group element.
    obs_feature_list = []
    obs_next_feature_list = []
    action_list = []
    rewards_list = []
    task_yaw_angle_list = []

    g_obs_feature = {}
    g_obs_next_feature = {}
    g_action = {}

    for i in range(getattr(generator, "order", 0)):
        g_obs_feature[f"obs_feature_{i}"] = []
        g_obs_next_feature[f"obs_feature_{i}"] = []
        g_action[f"action_{i}"] = []

    obs_extractor.eval()
    action_constructor.eval()
    obs_extractor.to(device)
    action_constructor.to(device)
    generator.to(device)

    for batch in tqdm(dataloader, desc="Building symmetry evaluation dataset"):
        obs_raw = to_tensor(batch["obs_raw"], dtype=torch.float32, device=device)
        obs_raw_next = to_tensor(batch["obs_raw_next"], dtype=torch.float32, device=device)
        action = to_tensor(batch["action"], dtype=torch.float32, device=device)
        reward = to_tensor(batch["reward"], dtype=torch.float32, device=device)
        try:
            task_yaw_angle = to_tensor(batch["task_yaw_angle"], dtype=torch.float32, device=device)
        except Exception as e:
            print(f"Error occurred while loading task_yaw_angle: {e}")
            task_yaw_angle = torch.zeros_like(reward)  # Fallback to zeros if not available.

        # Extract obs features.
        batch_g_obs_feature = obs_extractor(obs_raw)
        obs_feature_list.append(to_numpy(batch_g_obs_feature["obs_feature"]))
        for k, v in g_obs_feature.items():
            v.append(to_numpy(batch_g_obs_feature[k]))

        # Extract next obs features.
        batch_g_obs_next_feature = obs_extractor(obs_raw_next)
        obs_next_feature_list.append(to_numpy(batch_g_obs_next_feature["obs_feature"]))
        for k, v in g_obs_next_feature.items():
            v.append(to_numpy(batch_g_obs_next_feature[k]))

        # Construct actions.
        batch_g_action = action_constructor(action)
        action_list.append(to_numpy(batch_g_action["action"]))
        for k, v in g_action.items():
            v.append(to_numpy(batch_g_action[k]))

        # Rewards.
        rewards_list.append(to_numpy(reward))

        # Task yaw_angle.
        task_yaw_angle_list.append(to_numpy(task_yaw_angle))

    # Concatenate.
    for k in list(g_obs_feature.keys()):
        g_obs_feature[k] = np.concatenate(g_obs_feature[k], axis=0)
        if verbose:
            print(f"Dataset {k} shape: {g_obs_feature[k].shape}")

    for k in list(g_obs_next_feature.keys()):
        g_obs_next_feature[k] = np.concatenate(g_obs_next_feature[k], axis=0)
        if verbose:
            print(f"Dataset {k} shape: {g_obs_next_feature[k].shape}")

    for k in list(g_action.keys()):
        g_action[k] = np.concatenate(g_action[k], axis=0)
        if verbose:
            print(f"Dataset {k} shape: {g_action[k].shape}")

    obs_feature = np.concatenate(obs_feature_list, axis=0)
    obs_next_feature = np.concatenate(obs_next_feature_list, axis=0)
    action = np.concatenate(action_list, axis=0)
    rewards = np.concatenate(rewards_list, axis=0)
    task_yaw_angles = np.concatenate(task_yaw_angle_list, axis=0)

    if verbose:
        print(f"Dataset reward shape: {rewards.shape}")

    return {
        "obs_feature": obs_feature,
        "obs_next_feature": obs_next_feature,
        "action": action,
        "rewards": rewards,
        "g_obs_feature": g_obs_feature,
        "g_obs_next_feature": g_obs_next_feature,
        "g_action": g_action,
        "task_yaw_angles": task_yaw_angles,
    }


@torch.inference_mode()
def build_invertibility_evaluation_dataset(
    eval_dataset,
    obs_extractor: torch.nn.Module,
    action_constructor: torch.nn.Module,
    obs_inverter: torch.nn.Module,
    action_inverter: torch.nn.Module,
    generator: torch.nn.Module,
    device=None,
    batch_size: int = 256,
    num_workers: int = 0,
    verbose: bool = True,
):
    """Compute ``g^-1(g(x))`` for every transition and every group element ``g``.

    Args:
        eval_dataset: Dataset of raw transitions.
        obs_extractor: Module that maps raw observations to features.
        action_constructor: Module that maps actions to their transforms.
        obs_inverter: Module that returns the features of ``g^-1(g(x))`` for
            every element.
        action_inverter: Module that maps transformed actions back.
        generator: Finite group whose ``order`` sets the number of elements.
        device: Torch device used for tensors and modules.
        batch_size: Batch size for the data loader.
        num_workers: Number of data loader workers.
        verbose: Whether to print the array shapes.

    Returns:
        Dictionary with the untransformed ``obs_feature``, ``obs_next_feature``,
        ``action`` and ``rewards``, and the round trips ``g_inv_g_obs_feature``,
        ``g_inv_g_obs_next_feature`` and ``g_inv_g_action`` (dictionaries keyed by
        element).
    """
    dataloader = torch.utils.data.DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )

    obs_feature_list = []
    obs_next_feature_list = []
    action_list = []
    rewards_list = []

    g_inv_g_obs_feature = {}
    g_inv_g_obs_next_feature = {}
    g_inv_g_action = {}

    for i in range(getattr(generator, "order", 0)):
        g_inv_g_obs_feature[f"obs_feature_{i}"] = []
        g_inv_g_obs_next_feature[f"obs_feature_{i}"] = []
        g_inv_g_action[f"action_{i}"] = []

    obs_extractor.eval()
    action_constructor.eval()
    obs_inverter.eval()
    action_inverter.eval()
    obs_extractor.to(device)
    action_constructor.to(device)
    obs_inverter.to(device)
    action_inverter.to(device)
    generator.to(device)

    for batch in tqdm(dataloader, desc="Building symmetry inverse evaluation dataset"):
        obs_raw = to_tensor(batch["obs_raw"], dtype=torch.float32, device=device)
        obs_raw_next = to_tensor(batch["obs_raw_next"], dtype=torch.float32, device=device)
        action = to_tensor(batch["action"], dtype=torch.float32, device=device)
        reward = to_tensor(batch["reward"], dtype=torch.float32, device=device)

        batch_obs_feature = obs_extractor(obs_raw)
        batch_g_inv_g_obs_feature = obs_inverter(obs_raw)
        obs_feature_list.append(to_numpy(batch_obs_feature["obs_feature"]))
        for i in range(getattr(generator, "order", 0)):
            g_inv_g_obs_feature[f"obs_feature_{i}"].append(
                to_numpy(batch_g_inv_g_obs_feature[f"obs_feature_{i}"])
            )

        batch_obs_next_feature = obs_extractor(obs_raw_next)
        batch_g_inv_g_obs_next_feature = obs_inverter(obs_raw_next)
        obs_next_feature_list.append(to_numpy(batch_obs_next_feature["obs_feature"]))
        for i in range(getattr(generator, "order", 0)):
            g_inv_g_obs_next_feature[f"obs_feature_{i}"].append(
                to_numpy(batch_g_inv_g_obs_next_feature[f"obs_feature_{i}"])
            )

        batch_g_action = action_constructor(action)
        batch_g_inv_g_action = action_inverter(batch_g_action)
        action_list.append(to_numpy(batch_g_action["action"]))
        for i in range(getattr(generator, "order", 0)):
            g_inv_g_action[f"action_{i}"].append(to_numpy(batch_g_inv_g_action[f"action_{i}"]))

        rewards_list.append(to_numpy(reward))

    for k in list(g_inv_g_obs_feature.keys()):
        g_inv_g_obs_feature[k] = np.concatenate(g_inv_g_obs_feature[k], axis=0)
        if verbose:
            print(f"Dataset {k} shape: {g_inv_g_obs_feature[k].shape}")

    for k in list(g_inv_g_obs_next_feature.keys()):
        g_inv_g_obs_next_feature[k] = np.concatenate(g_inv_g_obs_next_feature[k], axis=0)
        if verbose:
            print(f"Dataset {k} shape: {g_inv_g_obs_next_feature[k].shape}")

    for k in list(g_inv_g_action.keys()):
        g_inv_g_action[k] = np.concatenate(g_inv_g_action[k], axis=0)
        if verbose:
            print(f"Dataset {k} shape: {g_inv_g_action[k].shape}")

    obs_feature = np.concatenate(obs_feature_list, axis=0)
    obs_next_feature = np.concatenate(obs_next_feature_list, axis=0)
    action = np.concatenate(action_list, axis=0)
    rewards = np.concatenate(rewards_list, axis=0)

    if verbose:
        print(f"Dataset reward shape: {rewards.shape}")

    return {
        "obs_feature": obs_feature,
        "obs_next_feature": obs_next_feature,
        "action": action,
        "rewards": rewards,
        "g_inv_g_obs_feature": g_inv_g_obs_feature,
        "g_inv_g_obs_next_feature": g_inv_g_obs_next_feature,
        "g_inv_g_action": g_inv_g_action,
    }


@torch.inference_mode()
def build_compatibility_evaluation_dataset(
    eval_dataset,
    obs_compatibility_extractor: torch.nn.Module,
    action_compatibility_constructor: torch.nn.Module,
    generator: torch.nn.Module,
    device=None,
    batch_size: int = 256,
    num_workers: int = 0,
    verbose: bool = True,
):
    """Compare ``(hg)x`` with ``h(g(x))`` for every pair of group elements.

    Args:
        eval_dataset: Dataset of raw transitions.
        obs_compatibility_extractor: Module that returns the observation features of
            ``h(g(x))`` and ``(hg)x`` for every pair ``(i, j)``.
        action_compatibility_constructor: Module that does the same for actions.
        generator: Finite group whose ``order`` sets the number of elements.
        device: Torch device used for tensors and modules.
        batch_size: Batch size for the data loader.
        num_workers: Number of data loader workers.
        verbose: Whether to print the array shapes.

    Returns:
        Dictionary with ``H_G_*`` (sequential transforms) and ``HG_*``
        (composed transforms) for ``obs_feature``, ``obs_next_feature`` and ``action``,
        keyed ``obs_feature_{i}_{j}`` and ``action_{i}_{j}``, plus the
        untransformed ``obs_feature``, ``obs_next_feature``, ``action`` and ``rewards``.
    """
    dataloader = torch.utils.data.DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )

    # Pre-create one list per pair of group elements.
    hg_obs_feature = {}
    hg_obs_next_feature = {}
    hg_action = {}
    h_g_obs_feature = {}
    h_g_obs_next_feature = {}
    h_g_action = {}
    obs_feature_list = []
    obs_next_feature_list = []
    action_list = []
    rewards_list = []

    for i in range(getattr(generator, "order", 0)):
        for j in range(getattr(generator, "order", 0)):
            hg_obs_feature[f"obs_feature_{i}_{j}"] = []
            hg_obs_next_feature[f"obs_feature_{i}_{j}"] = []
            hg_action[f"action_{i}_{j}"] = []
            h_g_obs_feature[f"obs_feature_{i}_{j}"] = []
            h_g_obs_next_feature[f"obs_feature_{i}_{j}"] = []
            h_g_action[f"action_{i}_{j}"] = []

    obs_compatibility_extractor.eval()
    action_compatibility_constructor.eval()
    obs_compatibility_extractor.to(device)
    action_compatibility_constructor.to(device)
    generator.to(device)

    for batch in tqdm(dataloader, desc="Building symmetry grid evaluation dataset"):
        obs_raw = to_tensor(batch["obs_raw"], dtype=torch.float32, device=device)
        obs_raw_next = to_tensor(batch["obs_raw_next"], dtype=torch.float32, device=device)
        action = to_tensor(batch["action"], dtype=torch.float32, device=device)
        reward = to_tensor(batch["reward"], dtype=torch.float32, device=device)

        # Extract obs grid features.
        batch_h_g_obs_feature, batch_hg_obs_feature = obs_compatibility_extractor(obs_raw)
        obs_feature_list.append(to_numpy(batch_hg_obs_feature["obs_feature"]))
        for k, v in h_g_obs_feature.items():
            v.append(to_numpy(batch_h_g_obs_feature[k]))
        for k, v in hg_obs_feature.items():
            v.append(to_numpy(batch_hg_obs_feature[k]))

        # Extract next obs grid features.
        batch_h_g_obs_next_feature, batch_hg_obs_next_feature = obs_compatibility_extractor(obs_raw_next)
        obs_next_feature_list.append(to_numpy(batch_hg_obs_next_feature["obs_feature"]))
        for k, v in h_g_obs_next_feature.items():
            v.append(to_numpy(batch_h_g_obs_next_feature[k]))
        for k, v in hg_obs_next_feature.items():
            v.append(to_numpy(batch_hg_obs_next_feature[k]))

        # Construct actions.
        batch_h_g_action, batch_hg_action = action_compatibility_constructor(action)
        action_list.append(to_numpy(batch_hg_action["action"]))
        for k, v in h_g_action.items():
            v.append(to_numpy(batch_h_g_action[k]))
        for k, v in hg_action.items():
            v.append(to_numpy(batch_hg_action[k]))

        # Rewards.
        rewards_list.append(to_numpy(reward))

    # Concatenate.
    for k in list(h_g_obs_feature.keys()):
        h_g_obs_feature[k] = np.concatenate(h_g_obs_feature[k], axis=0)
        if verbose:
            print(f"Dataset {k} shape: {h_g_obs_feature[k].shape}")

    for k in list(hg_obs_feature.keys()):
        hg_obs_feature[k] = np.concatenate(hg_obs_feature[k], axis=0)
        if verbose:
            print(f"Dataset {k} shape: {hg_obs_feature[k].shape}")

    for k in list(h_g_obs_next_feature.keys()):
        h_g_obs_next_feature[k] = np.concatenate(h_g_obs_next_feature[k], axis=0)
        if verbose:
            print(f"Dataset {k} shape: {h_g_obs_next_feature[k].shape}")

    for k in list(hg_obs_next_feature.keys()):
        hg_obs_next_feature[k] = np.concatenate(hg_obs_next_feature[k], axis=0)
        if verbose:
            print(f"Dataset {k} shape: {hg_obs_next_feature[k].shape}")

    for k in list(h_g_action.keys()):
        h_g_action[k] = np.concatenate(h_g_action[k], axis=0)
        if verbose:
            print(f"Dataset {k} shape: {h_g_action[k].shape}")

    for k in list(hg_action.keys()):
        hg_action[k] = np.concatenate(hg_action[k], axis=0)
        if verbose:
            print(f"Dataset {k} shape: {hg_action[k].shape}")

    obs_feature = np.concatenate(obs_feature_list, axis=0)
    obs_next_feature = np.concatenate(obs_next_feature_list, axis=0)
    action = np.concatenate(action_list, axis=0)
    rewards = np.concatenate(rewards_list, axis=0)


    if verbose:
        print(f"Dataset reward shape: {rewards.shape}")

    return {
        "h_g_obs_feature": h_g_obs_feature,
        "h_g_obs_next_feature": h_g_obs_next_feature,
        "h_g_action": h_g_action,
        "hg_obs_feature": hg_obs_feature,
        "hg_obs_next_feature": hg_obs_next_feature,
        "hg_action": hg_action,
        "rewards": rewards,
        "obs_feature": obs_feature,
        "obs_next_feature": obs_next_feature,
        "action": action,
    }
