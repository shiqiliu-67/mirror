"""Helpers for freezing networks and for normalizing tensors."""

from contextlib import contextmanager
import torch


class DummyOptimizer:
    """Fallback optimizer that does nothing when a module has no parameters."""

    def zero_grad(self):
        """Do nothing."""
        pass

    def step(self):
        """Do nothing."""
        pass


def freeze_network(network):
    """Disable gradients for all parameters of ``network`` and return it."""
    for param in network.parameters():
        param.requires_grad = False
    return network


@contextmanager
def temp_freeze_network(model):
    """Context manager that disables gradients of ``model`` and restores them on exit."""
    saved = {p: p.requires_grad for p in model.parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p in model.parameters():
            p.requires_grad_(saved[p])

def normalize_tensor(
        x: torch.Tensor,
        x_mean: torch.Tensor,
        x_std: torch.Tensor,
        x_max: torch.Tensor,
        x_min: torch.Tensor,
        method: str,
        dim: int,
        eps: float = 1e-6
    ):
    """Normalize ``x`` with per-channel statistics along dimension ``dim``.

    Args:
        x: Tensor to normalize.
        x_mean: Mean per channel.
        x_std: Standard deviation per channel.
        x_max: Maximum per channel.
        x_min: Minimum per channel.
        method: ``"none"``, ``"mean"`` (subtract the mean), ``"std"`` (divide
            by the standard deviation), ``"standard"`` (both), ``"minmax"`` or
            ``"range"`` (map ``[min, max]`` to ``[-1, 1]`` and clamp), or
            ``"scale"`` (divide by the mean standard deviation).
        dim: Channel dimension of ``x``.
        eps: Constant added to denominators.

    Returns:
        Normalized tensor.

    Raises:
        ValueError: If ``method`` is not supported.
    """
    if method == 'none':
        return x
    shape = [1] * len(x.shape)
    shape[dim] = -1

    if method == "mean":
        x_mean = x_mean.reshape(shape).detach().to(x.device)
        return x - x_mean
    elif method == 'std':
        x_std = x_std.reshape(shape).detach().to(x.device)
        return x / (x_std + eps)
    elif method == "standard":
        x_mean = x_mean.reshape(shape).detach().to(x.device)
        x_std = x_std.reshape(shape).detach().to(x.device)
        return (x - x_mean) / (x_std + eps)
    elif method in ("minmax", "range"):
        x_max = x_max.reshape(shape).detach().to(x.device)
        x_min = x_min.reshape(shape).detach().to(x.device)
        x_norm = 2 * (x - x_min) / (x_max - x_min + eps) - 1
        x_norm = torch.clamp(x_norm, -1, 1)
        return x_norm
    elif method == "scale":
        x_std = x_std.reshape(shape).detach().to(x.device)
        return x / (x_std.mean() + eps)
    else:
        raise ValueError(f"'{method}' normalization is not supported")

def denormalize_tensor(
        x: torch.Tensor,
        x_mean: torch.Tensor,
        x_std: torch.Tensor,
        x_max: torch.Tensor,
        x_min: torch.Tensor,
        method: str,
        dim: int
    ):
    """Map values normalized by :func:`normalize_tensor` back to the original scale.

    This inverts :func:`normalize_tensor` up to its ``eps`` terms and clamping.

    Args:
        x: Normalized tensor.
        x_mean: Mean per channel.
        x_std: Standard deviation per channel.
        x_max: Maximum per channel.
        x_min: Minimum per channel.
        method: Normalization method; see :func:`normalize_tensor`.
        dim: Channel dimension of ``x``.

    Returns:
        Tensor in the original scale.

    Raises:
        ValueError: If ``method`` is not supported.
    """
    if method == 'none':
        return x
    shape = [1] * len(x.shape)
    shape[dim] = -1

    if method == "mean":
        x_mean = x_mean.reshape(shape).detach().to(x.device)
        return x + x_mean
    elif method == 'std':
        x_std = x_std.reshape(shape).detach().to(x.device)
        return x * x_std
    elif method == "standard":
        x_mean = x_mean.reshape(shape).detach().to(x.device)
        x_std = x_std.reshape(shape).detach().to(x.device)
        return (x * x_std) + x_mean
    elif method in ("minmax", "range"):
        x_max = x_max.reshape(shape).detach().to(x.device)
        x_min = x_min.reshape(shape).detach().to(x.device)
        return (x + 1) * (x_max - x_min + 1e-8) / 2 + x_min
    elif method == "scale":
        return x * x_std.mean()
    else:
        raise ValueError(f"'{method}' denormalization is not supported")



