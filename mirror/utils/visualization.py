"""Draw actions and images as RGB arrays for logs and videos."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
from mirror.utils.colors import FIGURE_COLOR_PALETTE


def visualize_action(action, labels=None):
    """Draw an action, or a batch of actions, as bar charts.

    Args:
        action: Action of shape ``(D,)`` or batch of shape ``(B, D)``.
        labels: Bar labels, one per action component.

    Returns:
        RGB image of shape ``(H, W, 3)``, or a stack of shape
        ``(B, H, W, 3)`` for a batch.
    """
    if action.ndim == 2:
        vis_list = [_visualize_action(a, labels) for a in action]
        vis = np.stack(vis_list)
        return vis
    else:
        return _visualize_action(action, labels)


def _visualize_action(action, labels=None):
    """Draw one action as a bar chart on ``[-1, 1]`` and return it as an RGB image."""
    fig = Figure(figsize=(4, 4), dpi=100)
    canvas = FigureCanvas(fig)
    ax = fig.add_subplot(111)
    bars = ax.bar(labels, action, color=FIGURE_COLOR_PALETTE[2])
    ax.tick_params(axis='x', labelsize=22)

    # Zero baseline for context.
    ax.axhline(0)

    # Add value labels above/below bars.
    for b, v in zip(bars, action):
        y = b.get_height()
        x = b.get_x() + b.get_width()/2
        offset = 0.1 if v >= 0 else -0.1
        va = "bottom" if v >= 0 else "top"
        ax.text(x, y + offset, f"{v:.2f}", ha="center", va=va, fontsize=14)

    # Give a little vertical padding so labels don't clip.
    ymax = 1.0
    ymin = -1.0
    pad = 0.1
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.tick_params(axis='y', labelsize=14)


    # Render to RGB array (no alpha, no Tk)
    canvas.draw()
    image = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
    return image


def _visualize_image(obs):
    """Convert one ``[3, H, W]`` or ``[H, W, 3]`` image to a ``uint8`` ``[H, W, 3]`` array."""
    # Move channels last if needed.
    if obs.shape[0] == 3:
        obs = np.transpose(obs, (1, 2, 0))
    else:
        assert obs.shape[2] == 3, f"Unexpected image shape {obs.shape}"

    vis = np.clip(np.rint(obs), 0, 255).astype(np.uint8)
    return vis


def visualize_image(obs):
    """Convert an image, or a batch of images, to ``uint8`` channel-last arrays.

    Args:
        obs: Image of shape ``[3, H, W]`` or ``[H, W, 3]``, or a batch of
            such images.

    Returns:
        Array of shape ``[H, W, 3]``, or ``[B, H, W, 3]`` for a batch.

    Raises:
        ValueError: If ``obs`` is neither 3- nor 4-dimensional.
    """
    if obs.ndim == 3:
        return _visualize_image(obs)
    elif obs.ndim == 4:
        vis_list = [_visualize_image(o) for o in obs]
        vis = np.stack(vis_list)
        return vis
    else:
        raise ValueError(f"Unexpected observation shape {obs.shape} for image visualization.")
