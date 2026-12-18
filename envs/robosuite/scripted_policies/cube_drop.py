"""Scripted policy for the Cube Dropping task."""

import numpy as np

from envs.robosuite.scripted_policies.base import StagePolicy, VectorizedPolicy


class CubeDropPolicy(VectorizedPolicy):
    """Cube Dropping scripted policy for a vectorized environment."""

    def __init__(self, num_envs):
        """Create one `SingleCubeDropPolicy` per environment.

        Args:
            num_envs: Number of vectorized environments.
        """
        super().__init__(num_envs, SingleCubeDropPolicy)


class SingleCubeDropPolicy(StagePolicy):
    """Pick up the cube and drop it into the pot.

    Stages: approach above the cube, go down, grasp, lift, move above the pot,
    and open the gripper.
    """

    def __init__(self):
        """Set up the stages and gains for the 4-D action (position and gripper)."""
        self.gripper_open = -0.5
        self.gripper_close = 0.5
        self.cube_pos = None
        self.cube_yaw = None
        self.cube_pos_init = None
        self.cube_yaw_init = None
        self.pot_pos = None
        self.pot_yaw = None
        self.pot_pos_init = None
        self.pot_yaw_init = None
        super().__init__(
            stages={
                "approach": {
                    "tol_pos": 0.1,
                    "tol_yaw": np.inf,
                    "success_required": 2,
                    "timeout": 100,
                },
                "down": {
                    "tol_pos": 0.05,
                    "tol_yaw": np.inf,
                    "success_required": 2,
                    "timeout": 100,
                },
                "grasp": {
                    "tol_pos": 0.05,
                    "tol_yaw": np.inf,
                    "success_required": 2,
                    "timeout": 100,
                },
                "lift": {
                    "tol_pos": 0.1,
                    "tol_yaw": np.inf,
                    "success_required": 2,
                    "timeout": 100,
                },
                "hover": {
                    "tol_pos": 0.1,
                    "tol_yaw": np.inf,
                    "success_required": 2,
                    "timeout": 100,
                },
                "drop": {
                    "tol_pos": 0.1,
                    "tol_yaw": np.inf,
                    "success_required": 2,
                    "timeout": 100,
                },
            },
            action_dim=4,
            k_pos=[8.0, 8.0, 8.0],
            k_yaw=0.0,
            action_std=np.zeros(4),
            gripper_action_idx=3,
        )

    def decompose_state(self, obs):
        """Read the end-effector, cube and pot poses from the observation.

        The cube and pot poses from the first step of an episode are kept as targets.

        Args:
            obs: Observation dict of a single environment.
        """
        self.eef_pos = self.as_array(obs["robot_eef_pos"])
        self.eef_yaw = self.as_scalar(obs["robot_eef_yaw"])
        self.cube_pos = self.as_array(obs["cube_pos"])
        self.cube_yaw = self.as_scalar(obs["cube_yaw"])
        self.pot_pos = self.as_array(obs["pot_pos"])
        self.pot_yaw = self.as_scalar(obs["pot_yaw"])

        self.remember_initial("cube_pos_init", self.cube_pos)
        self.remember_initial("cube_yaw_init", self.cube_yaw)
        self.remember_initial("pot_pos_init", self.pot_pos)
        self.remember_initial("pot_yaw_init", self.pot_yaw)

    def after_reset(self):
        """Forget the initial cube and pot poses."""
        self.cube_pos_init = None
        self.cube_yaw_init = None
        self.pot_pos_init = None
        self.pot_yaw_init = None

    def get_stage_command(self):
        """Return ``(target_pos, target_yaw, gripper)`` for the current stage."""
        if self.stage_name == "approach":
            return self.cube_pos_init + np.array([0.0, 0.0, 0.2]), self.cube_yaw_init, self.gripper_open
        if self.stage_name == "down":
            return self.cube_pos_init + np.array([0.0, 0.0, -0.02]), self.cube_yaw_init, self.gripper_open
        if self.stage_name == "grasp":
            return self.cube_pos_init + np.array([0.0, 0.0, -0.02]), self.cube_yaw_init, self.gripper_close
        if self.stage_name == "lift":
            return self.cube_pos_init + np.array([0.0, 0.0, 0.2]), self.cube_yaw_init, self.gripper_close
        if self.stage_name == "hover":
            return self.pot_pos_init + np.array([0.0, 0.0, 0.2]), self.pot_yaw_init, self.gripper_close
        return self.pot_pos_init + np.array([0.0, 0.0, 0.2]), self.pot_yaw_init, self.gripper_open

    def should_reset(self):
        """Return True to restart from the first stage.

        This happens when the pot moved more than 5 cm (a new episode started)
        or when, in the drop stage, the cube is more than 5 cm from the pot
        horizontally.
        """
        if np.linalg.norm(self.pot_pos[:2] - self.pot_pos_init[:2]) > 0.05:
            return True
        return self.stage_name == "drop" and np.linalg.norm(self.cube_pos[:2] - self.pot_pos[:2]) > 0.05
