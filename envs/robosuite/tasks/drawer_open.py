# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].
#
# Drawer Opening variant of the MimicGen-derived drawer task in drawer_close.py
# (MimicGen: https://github.com/NVlabs/mimicgen), modified by the MIRROR authors
# (2025-2026). Distributed under the NVIDIA Source Code License (non-commercial
# use only); full text: licenses/LICENSE-NVIDIA-MimicGen.txt.
# The MIT License in the repository root does not apply to this file.

"""Drawer Opening task: pull a closed drawer open."""

import numpy as np

from envs.robosuite.tasks.drawer_close import DrawerClose


class DrawerOpen(DrawerClose):
    """
    Drawer manipulation task where the robot opens a closed drawer.

    This class reuses `DrawerClose` and only changes the initial drawer
    opening range plus the reward / success logic.
    """

    def __init__(self, *args, **kwargs):
        """Initialize the task with the drawer fully closed.

        Takes the arguments of `DrawerClose`; ``drawer_init_open_range`` is
        always overridden with ``(0.0, 0.0)``.
        """
        kwargs["drawer_init_open_range"] = (0.0, 0.0)
        super().__init__(*args, **kwargs)

    def reward_components(self, action=None):
        """Compute the named reward terms stored in ``info`` at every step.

        Args:
            action: Action applied in this step, or None.

        Returns:
            dict: ``r_reach``, ``r_open``, ``r_yaw`` (gripper-handle yaw
            alignment) and ``r_action`` (negative mean squared action).
        """
        # Reaching term.
        handle_pos = np.array(self.sim.data.get_site_xpos("DrawerObject_handle_site"))
        handle_pos += self.table_offset
        gripper_pos = self._gripper_pos(self.robots[0].gripper)
        dist = min([np.linalg.norm(x - handle_pos) for x in gripper_pos])
        r_reach = 1.0 - np.tanh(10.0 * dist)

        # Drawer opening progress.
        r_open = np.tanh(1.0 * self._drawer_out_percent())

        # Yaw alignment term.
        yaw_diff = self._gripper_to_target_yaw(
            gripper=self.robots[0].gripper,
            target="DrawerObject_handle_site",
            target_type="site",
            return_distance=False,
        )
        r_yaw = np.sin(yaw_diff) ** 2

        # Action penalty.
        if action is not None:
            r_action = -np.mean(action ** 2)
        else:
            r_action = 0.0

        return {
            "r_reach": float(r_reach),
            "r_open": float(r_open),
            "r_yaw": float(r_yaw),
            "r_action": float(r_action),
        }

    def reward(self, action=None):
        """Return the task reward: 2.25 on success, otherwise the shaped reward if enabled.

        Args:
            action: Action applied in this step, or None.

        Returns:
            float: Reward, scaled by ``reward_scale / 2.25`` when ``reward_scale`` is set.
        """
        reward = 0.0

        if self._check_success():
            reward = 2.25

        elif self.reward_shaping:
            r_dict = self.reward_components(action=action)
            r_reach = r_dict["r_reach"]
            r_open = r_dict["r_open"]
            r_yaw = r_dict["r_yaw"]

            # Reaching term.
            reward += 0.5 * r_reach

            # Drawer opening progress.
            reward += 0.5 * r_open

            # Yaw alignment term.
            reward *= r_yaw

        if self.reward_scale is not None:
            reward *= self.reward_scale / 2.25

        return float(reward)

    def _check_success(self):
        """
        Check if task is complete.
        """
        # Check for open drawer.
        drawer_open = self._drawer_out_percent() > 0.8  # More than 80% open.
        if not self._episode_ever_success and drawer_open:
            self._num_success += 1
            self._episode_ever_success = True
        return drawer_open
