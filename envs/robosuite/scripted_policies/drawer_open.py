"""Scripted policy for the Drawer Opening task."""

import numpy as np

from envs.robosuite.scripted_policies.base import StagePolicy, VectorizedPolicy


class DrawerOpenPolicy(VectorizedPolicy):
    """Drawer Opening scripted policy for a vectorized environment."""

    def __init__(self, num_envs):
        """Create one `SingleDrawerOpenPolicy` per environment.

        Args:
            num_envs: Number of vectorized environments.
        """
        super().__init__(num_envs, SingleDrawerOpenPolicy)


class SingleDrawerOpenPolicy(StagePolicy):
    """Hook the drawer handle and pull the drawer open.

    Stages: approach above the handle, go down onto it, and pull it 20 cm
    along the drawer axis.
    """

    def __init__(self):
        """Set up the stages and gains for the 4-D action (position and yaw)."""
        self.drawer_handle_pos = None
        self.drawer_yaw = None
        super().__init__(
            stages={
                "approach": {
                    "tol_pos": 0.04,
                    "tol_yaw": 0.5,
                    "success_required": 2,
                    "timeout": 100,
                },
                "grab": {
                    "tol_pos": 0.02,
                    "tol_yaw": 0.5,
                    "success_required": 2,
                    "timeout": 100,
                },
                "pull": {
                    "tol_pos": 0.02,
                    "tol_yaw": 0.1,
                    "success_required": 5,
                    "timeout": 100,
                },
            },
            action_dim=4,
            k_pos=[8.0, 8.0, 8.0],
            k_yaw=4.0,
            action_std=np.zeros(4),
            yaw_action_idx=3,
        )

    def decompose_state(self, obs):
        """Read the end-effector pose, the drawer yaw and the handle position from the observation.

        Args:
            obs: Observation dict of a single environment.
        """
        self.eef_pos = self.as_array(obs["robot_eef_pos"])
        self.eef_yaw = self.as_scalar(obs["robot_eef_yaw"])
        self.drawer_yaw = self.as_scalar(obs["drawer_yaw"])
        self.drawer_handle_pos = self.as_array(obs["drawer_handle_pos"])

    def get_stage_command(self):
        """Return ``(target_pos, target_yaw, gripper)`` for the current stage.

        The gripper is not commanded, so ``gripper`` is None.
        """
        target_yaw = self.choose_closest_yaw(self.drawer_yaw, self.drawer_yaw + np.pi)

        if self.stage_name == "approach":
            target_pos = self.drawer_handle_pos + np.array([0.0, 0.0, 0.05])
        elif self.stage_name == "grab":
            target_pos = self.drawer_handle_pos + np.array([0.0, 0.0, -0.02])
        else:
            target_pos = self.drawer_handle_pos + np.array([
                np.sin(self.drawer_yaw) * 0.2,
                np.cos(self.drawer_yaw) * -0.2,
                -0.02,
            ])
        return target_pos, target_yaw, None

    def should_reset(self):
        """Return True to restart when the end effector is more than 5 cm from the handle while pulling."""
        return self.stage_name == "pull" and np.linalg.norm(self.eef_pos - self.drawer_handle_pos) > 0.05