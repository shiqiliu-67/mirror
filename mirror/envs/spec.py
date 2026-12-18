"""The interface between MIRROR and an environment.

MIRROR does not import any simulator. A config connects an environment by
naming an `EnvSpec` in ``basic.env_spec`` as ``"package.module:ATTRIBUTE"``,
for example ``"envs.robosuite:CUBE_DROP"``. The four robosuite tasks of the
paper are connected this way in ``envs/robosuite/__init__.py``.
"""

import importlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence

import gymnasium as gym
import numpy as np

from mirror.utils.visualization import visualize_action


@dataclass(frozen=True)
class EnvSpec:
    """How MIRROR builds, drives and displays one environment.

    ``make_env(env_kwargs=..., seed=..., render=...)`` returns one Gymnasium
    environment. MIRROR runs several of them in parallel, seeds them, and
    passes the ``env`` section of the config as ``env_kwargs``. The
    environment must follow these conventions:

    - The observation space is a ``gymnasium.spaces.Dict`` with one entry per
      name in ``env_kwargs["observation_modes"]``. Images are ``(C, H, W)``
      boxes with values in ``[0, 255]``; other observations are 1-D boxes.
    - The action space is a 1-D ``Box``.
    - ``info["reward_values"]`` holds the reward terms of each step, a vector
      of ``basic.reward_dim`` numbers. The symmetry discovery models predict
      them.
    - ``info["success"]`` says whether the task was solved. It is read when
      an episode ends, to compute success rates.
    - ``get_task_names()``, ``set_task_names(names)``, ``get_task_weights()``
      and ``set_task_weights(weights)`` get and set the task variants that
      episodes are drawn from (``env.task_names`` and ``env.task_weights`` in
      the configs). An environment with one variant can return ``["all"]``
      and ``[1.0]`` and ignore the setters.
    - ``env_kwargs["terminate_when_success"]`` is set to True when policies
      are evaluated and to False when their videos are recorded.
    - ``render`` is ``"auto"``, or True for the environments that record
      videos. With True, each ``info`` also holds ``"skipped_obs"`` and
      ``"rendered_images"``, the observations and rendered frames of the
      simulator steps inside one environment step. `mirror.envs.FrameSkip`
      adds them.

    Attributes:
        name: Name of the environment, used in messages.
        make_env: Function that builds one environment, as described above.
        action_labels: One label per action component, for action plots.
        visualize_obs: Function that maps a dictionary of observations to a
            dictionary of RGB images, for logs and videos.
        make_behavior_policy: Function that builds the scripted behavior
            policy for a number of parallel environments, or None. Data
            collection needs it. The policy's ``get_action(obs)`` maps a
            batch of observations to a batch of actions.
        ground_truth_observation_modes: Observations that data collection
            saves in the datasets for analysis, besides the configured
            observation modes. The models never take them as input.
    """

    name: str
    make_env: Callable[..., gym.Env]
    action_labels: Sequence[str]
    visualize_obs: Callable[[Dict[str, np.ndarray]], Dict[str, np.ndarray]]
    make_behavior_policy: Optional[Callable[[int], Any]] = None
    ground_truth_observation_modes: Sequence[str] = ()

    def visualize_action(self, action):
        """Draw an action, or a batch of actions, as bar charts.

        Args:
            action: Action of shape ``(D,)`` or batch of shape ``(B, D)``.

        Returns:
            RGB image, or a stack of RGB images for a batch.
        """
        return visualize_action(action, labels=list(self.action_labels))


def load_env_spec(entry_point: str) -> EnvSpec:
    """Import the `EnvSpec` that a config names.

    Args:
        entry_point: ``"package.module:ATTRIBUTE"``, the value of
            ``basic.env_spec``. The module is imported from the working
            directory or the installed packages.

    Returns:
        The environment spec.

    Raises:
        ValueError: If ``entry_point`` is not of the form ``module:attribute``.
        TypeError: If the attribute is not an `EnvSpec`.
    """
    module_name, separator, attribute = entry_point.partition(":")
    if not (separator and module_name and attribute):
        raise ValueError(f"basic.env_spec must look like 'package.module:ATTRIBUTE', got {entry_point!r}")
    env_spec = getattr(importlib.import_module(module_name), attribute)
    if not isinstance(env_spec, EnvSpec):
        raise TypeError(f"{entry_point} is a {type(env_spec).__name__}, not an EnvSpec")
    return env_spec
