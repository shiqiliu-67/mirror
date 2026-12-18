"""Images and action labels for the logs and videos of the robosuite tasks."""

from mirror.utils.visualization import visualize_image

# Labels of the action components: end-effector translation, yaw (psi) and
# gripper width (w).
DRAWER_ACTION_LABELS = (r"$\Delta x$", r"$\Delta y$", r"$\Delta z$", r"$\Delta \psi$")
CUBE_DROP_ACTION_LABELS = (r"$\Delta x$", r"$\Delta y$", r"$\Delta z$", r"$\Delta w$")
HAMMER_LIFT_ACTION_LABELS = (r"$\Delta x$", r"$\Delta y$", r"$\Delta z$", r"$\Delta \psi$", r"$\Delta w$")


def visualize_obs(obs_raw):
    """Convert the camera images of a robosuite observation to RGB images.

    Args:
        obs_raw: Mapping from observation mode to array. Entries whose name
            contains ``agentview_image`` are converted; others are skipped.

    Returns:
        Mapping from observation mode to ``uint8`` RGB image(s).
    """
    visualizations = {}
    for k, v in obs_raw.items():
        if "agentview_image" in k:
            visualizations[k] = visualize_image(v)
    return visualizations
