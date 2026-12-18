"""Run setup: seeding, device selection and the Weights & Biases mode."""

import os
import random
from typing import Any, Dict, Optional

import numpy as np
import torch


def set_seed(seed: int):
    """
    Set the random seed for Python, NumPy, and PyTorch (CPU and CUDA)
    to ensure reproducible results.

    Args:
        seed (int): The seed value to use.
    """
    # Python built-in RNG.
    random.seed(seed)
    # NumPy RNG.
    np.random.seed(seed)
    # PyTorch CPU RNG.
    torch.manual_seed(seed)
    # PyTorch GPU RNG (if you're using CUDA)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # Ensure cudnn uses deterministic algorithms (may slow down training)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Use deterministic algorithms for other operations (if available)
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True)


def setup_runtime(config: Dict[str, Any], seed_override: Optional[int]) -> tuple[int, torch.device]:
    """Set the random seed and choose the torch device for a run.

    Args:
        config: Configuration dictionary. The resolved seed is written to
            ``config["seed"]`` and the device is read from ``config["device"]``
            (default ``"cuda"``; CPU is used when CUDA is unavailable).
        seed_override: Seed for Python, NumPy and PyTorch. ``None`` means 0.

    Returns:
        Tuple containing the resolved seed and selected torch device.
    """
    seed = seed_override if seed_override is not None else 0
    set_seed(seed)
    config["seed"] = seed

    device_name = config.get("device", "cuda")
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    return seed, device


def get_wandb_mode() -> str:
    """Return the Weights & Biases mode used by the trainers.

    Runs are logged offline by default, so no W&B account or login is needed.
    Set the ``WANDB_MODE`` environment variable to ``online`` to sync runs to
    W&B, or to ``disabled`` to turn logging off.

    Returns:
        The value of ``WANDB_MODE`` if it is set, otherwise ``"offline"``.
    """
    return os.environ.get("WANDB_MODE", "offline")
