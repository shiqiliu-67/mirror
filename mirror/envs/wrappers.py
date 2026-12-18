# Copyright (c) 2025-2026 The MIRROR authors. MIT License.
# Adapted from gymnasium.wrappers.MaxAndSkipObservation (Gymnasium 1.2.3,
# gymnasium/wrappers/stateful_observation.py),
# Copyright (c) 2016 OpenAI, Copyright (c) 2022 Farama Foundation.
# MIT License (licenses/LICENSE-gymnasium.txt).

"""Frame-skip wrapper that repeats each action and averages the rewards."""

from __future__ import annotations

from typing import Any, SupportsFloat

import numpy as np

import gymnasium as gym
from gymnasium.core import ActType, ObsType, WrapperActType, WrapperObsType


class FrameSkip(
    gym.Wrapper[WrapperObsType, ActType, ObsType, ActType],
    gym.utils.RecordConstructorArgs,
):
    """Repeat each action for multiple env steps and return the last observation."""

    def __init__(
        self,
        env: gym.Env[ObsType, ActType],
        skip: int = 2,
        render: bool = False
    ):
        """Repeat each action for ``skip`` environment steps.

        Args:
            env: The environment to wrap.
            skip: Number of repeated environment steps per wrapper step.
            render: Whether to collect per-step rendered images and observations in
                the returned ``info`` dict.
        """
        gym.utils.RecordConstructorArgs.__init__(self, skip=skip)
        gym.Wrapper.__init__(self, env)

        if not np.issubdtype(type(skip), np.integer):
            raise TypeError(
                f"The skip is expected to be an integer, actual type: {type(skip)}"
            )
        if skip < 2:
            raise ValueError(
                f"The skip value needs to be equal or greater than two, actual value: {skip}"
            )

        self._skip = skip
        self._render = render

    def step(
        self, action: WrapperActType
    ) -> tuple[WrapperObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        """Step the environment with the given action for ``skip`` steps.

        Repeats the same action, averages rewards across the executed steps so one
        policy step keeps the same reward scale regardless of skip length, and
        returns the final observation. If the episode terminates or truncates early,
        only the executed steps are included in the average.

        Args:
            action: The action to step through the environment with.

        Returns:
            A tuple of ``(obs, reward, terminated, truncated, info)`` where ``obs``
            is the final observation from the repeated steps and ``reward`` is the
            average reward over those executed steps.
        """
        total_reward = 0.0
        num_skips = 0.0
        skipped_obs = []
        rendered_images = []
        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)

            # Append the skipped observations when rendering.
            if self._render:
                image = self.env.render()
                rendered_images.append(image)
                skipped_obs.append(obs)

            total_reward += float(reward)
            num_skips += 1.0
            if terminated or truncated:
                break
        avg_reward = total_reward / num_skips
        if self._render:
            info['rendered_images'] = rendered_images
            info['skipped_obs'] = skipped_obs
        return obs, avg_reward, terminated, truncated, info
