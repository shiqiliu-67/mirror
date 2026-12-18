"""Conversion between NumPy arrays and torch tensors in nested containers."""

from collections.abc import Mapping, Sequence

import numpy as np
import torch


def to_numpy(obj):
    """Recursively convert tensors inside a nested object to NumPy arrays.

    Args:
        obj: Tensor, mapping, sequence, or scalar value.

    Returns:
        Object with the same structure where torch tensors are detached,
        moved to CPU, and converted to NumPy arrays.
    """
    if torch.is_tensor(obj):
        return obj.detach().cpu().numpy()

    if isinstance(obj, Mapping):
        return {k: to_numpy(v) for k, v in obj.items()}

    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        return type(obj)(to_numpy(x) for x in obj)

    return obj


def to_tensor(obj, dtype=None, device=None, clone=False):
    """Recursively convert NumPy arrays inside a nested object to tensors.

    Args:
        obj: NumPy array, torch tensor, mapping, sequence, or scalar value.
        dtype: Optional dtype to apply to converted tensors.
        device: Optional torch device or device string.
        clone: Whether to clone tensors before returning.

    Returns:
        Object with the same structure where NumPy arrays are converted to
        torch tensors and tensors are moved/cast as requested.
    """
    # Mapping (e.g. dict) -> map values.
    if isinstance(obj, Mapping):
        return {k: to_tensor(v, device=device, dtype=dtype, clone=clone) for k, v in obj.items()}

    # Sequence (e.g. list, tuple) -> rebuild same type.
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        return type(obj)(to_tensor(x, device=device, dtype=dtype, clone=clone) for x in obj)

    # Already a tensor? Move if needed.
    if torch.is_tensor(obj):
        obj = obj.to(device)

    # NumPy array -> Tensor (shares CPU memory), then move.
    if isinstance(obj, np.ndarray):
        obj = torch.from_numpy(obj)

    # Move, cast, and copy as requested.
    if device is not None:
        obj = obj.to(device)

    if dtype is not None:
        obj = obj.to(dtype=dtype)

    if clone:
        obj = obj.clone()

    return obj
