"""Scripted policy for the Hammer Lifting task."""

import numpy as np

from envs.robosuite.scripted_policies.base import StagePolicy, VectorizedPolicy


class HammerLiftPolicy(VectorizedPolicy):
    """Hammer Lifting scripted policy for a vectorized environment."""

    def __init__(self, num_envs):
        """Create one `SingleHammerLiftPolicy` per environment.

        Args:
            num_envs: Number of vectorized environments.
        """
        super().__init__(num_envs, SingleHammerLiftPolicy)


class SingleHammerLiftPolicy(StagePolicy):
    """Grasp the hammer and lift it.

    Stages: approach above the hammer, go down, grasp, and lift.
    """

    def __init__(self):
        """Set up the stages and gains for the 5-D action (position, yaw and gripper)."""
        self.gripper_open = -0.5
        self.gripper_close = 0.5
        self.hammer_pos = None
        self.hammer_yaw = None
        self.hammer_pos_init = None
        self.hammer_yaw_init = None
        super().__init__(
            stages={
                "approach": {
                    "tol_pos": 0.1,
                    "tol_yaw": 0.2,
                    "success_required": 2,
                    "timeout": 100,
                },
                "down": {
                    "tol_pos": 0.05,
                    "tol_yaw": 0.2,
                    "success_required": 2,
                    "timeout": 100,
                },
                "grasp": {
                    "tol_pos": 0.05,
                    "tol_yaw": 0.1,
                    "success_required": 2,
                    "timeout": 100,
                },
                "lift": {
                    "tol_pos": 0.1,
                    "tol_yaw": 0.1,
                    "success_required": 2,
                    "timeout": 100,
                },
            },
            action_dim=5,
            k_pos=[8.0, 8.0, 8.0],
            k_yaw=8.0,
            action_std=np.zeros(5),
            yaw_action_idx=3,
            gripper_action_idx=4,
            position_scale="clip",
        )

    def decompose_state(self, obs):
        """Read the end-effector and hammer poses from the observation.

        The hammer pose from the first step of an episode is kept as the target.

        Args:
            obs: Observation dict of a single environment.
        """
        self.eef_pos = self.as_array(obs["robot_eef_pos"])
        self.eef_yaw = self.as_scalar(obs["robot_eef_yaw"])
        self.hammer_pos = self.as_array(obs["hammer_pos"])
        self.hammer_yaw = self.as_scalar(obs["hammer_yaw"])

        self.remember_initial("hammer_pos_init", self.hammer_pos)
        self.remember_initial("hammer_yaw_init", self.hammer_yaw)

    def after_reset(self):
        """Forget the initial hammer pose."""
        self.hammer_pos_init = None
        self.hammer_yaw_init = None

    def get_stage_command(self):
        """Return ``(target_pos, target_yaw, gripper)`` for the current stage."""
        target_pos = self.hammer_pos_init + np.array(
            [0.0, 0.0, 0.2 if self.stage_name in {"approach", "lift"} else -0.02]
        )
        target_yaw = self.hammer_yaw_init - 0.5 * np.pi
        gripper = self.gripper_open if self.stage_name in {"approach", "down"} else self.gripper_close
        return target_pos, target_yaw, gripper

    def should_reset(self):
        """Return True to restart when the hammer is more than 5 cm from the end effector while lifting."""
        return self.stage_name == "lift" and np.linalg.norm(self.hammer_pos - self.eef_pos) > 0.05
