"""Scripted policy for the Drawer Closing task."""

import numpy as np

from envs.robosuite.scripted_policies.base import StagePolicy, VectorizedPolicy


class DrawerClosePolicy(VectorizedPolicy):
    """Drawer Closing scripted policy for a vectorized environment."""

    def __init__(self, num_envs):
        """Create one `SingleDrawerClosePolicy` per environment.

        Args:
            num_envs: Number of vectorized environments.
        """
        super().__init__(num_envs, SingleDrawerClosePolicy)


class SingleDrawerClosePolicy(StagePolicy):
    """Push the open drawer closed.

    Stages: approach a point 10 cm from the handle along the drawer axis, go
    down to handle height, and push through to 10 cm on the other side of the
    handle.
    """

    def __init__(self):
        """Set up the stages and gains for the 4-D action (position and yaw)."""
        self.drawer_handle_pos = None
        self.drawer_yaw = None
        self.drawer_out_percent = None
        super().__init__(
            stages={
                "approach": {
                    "tol_pos": 0.05,
                    "tol_yaw": 0.05,
                    "success_required": 2,
                    "timeout": 100,
                },
                "down": {
                    "tol_pos": 0.05,
                    "tol_yaw": 0.05,
                    "success_required": 2,
                    "timeout": 100,
                },
                "push": {
                    "tol_pos": 0.01,
                    "tol_yaw": 0.1,
                    "success_required": 5,
                    "timeout": 100,
                },
            },
            action_dim=4,
            k_pos=[5.0, 5.0, 15.0],
            k_yaw=8.0,
            action_std=np.zeros(4),
            yaw_action_idx=3,
        )

    def decompose_state(self, obs):
        """Read the end-effector pose and the drawer state from the observation.

        A jump of more than 0.3 in the opening fraction means that a new episode
        started, and the policy restarts from the first stage.

        Args:
            obs: Observation dict of a single environment.
        """
        drawer_out_percent = self.as_scalar(obs["drawer_open_percent"])
        if self.drawer_out_percent is not None:
            if abs(drawer_out_percent - self.drawer_out_percent) > 0.3:
                self.reset()

        self.eef_pos = self.as_array(obs["robot_eef_pos"])
        self.eef_yaw = self.as_scalar(obs["robot_eef_yaw"])
        self.drawer_yaw = self.as_scalar(obs["drawer_yaw"])
        self.drawer_handle_pos = self.as_array(obs["drawer_handle_pos"])
        self.drawer_out_percent = drawer_out_percent

    def get_stage_command(self):
        """Return ``(target_pos, target_yaw, gripper)`` for the current stage.

        The gripper is not commanded, so ``gripper`` is None.
        """
        target_yaw = self.choose_closest_yaw(
            self.drawer_yaw + 0.5 * np.pi,
            self.drawer_yaw - 0.5 * np.pi,
        )

        if self.stage_name == "approach":
            target_pos = self.drawer_handle_pos + np.array([
                np.sin(self.drawer_yaw) * 0.1,
                np.cos(self.drawer_yaw) * -0.1,
                0.02,
            ])
        elif self.stage_name == "down":
            target_pos = self.drawer_handle_pos + np.array([
                np.sin(self.drawer_yaw) * 0.1,
                np.cos(self.drawer_yaw) * -0.1,
                -0.02,
            ])
        else:
            target_pos = self.drawer_handle_pos + np.array([
                np.sin(self.drawer_yaw) * -0.1,
                np.cos(self.drawer_yaw) * 0.1,
                -0.02,
            ])
        return target_pos, target_yaw, None
