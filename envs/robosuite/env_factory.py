"""Build one robosuite task with the robot, controller and wrappers of the paper."""

import os

import numpy as np
import robosuite as suite
from gymnasium.spaces import Box, Dict
from gymnasium.wrappers import TransformAction, TransformObservation
from robosuite.controllers.composite.composite_controller_factory import refactor_composite_controller_config
from robosuite.wrappers import GymWrapper

from mirror.envs.wrappers import FrameSkip


OSC_OUTPUT_MIN = (-0.025, -0.025, -0.025, -0.1, -0.1, -0.1)
OSC_OUTPUT_MAX = (0.025,  0.025,  0.025,  0.1,  0.1,  0.1)
OSC_KP = (150, 150, 150, 1e3, 1e3, 150)


def get_robosuite_action_space(yaw=False, gripper=False):
    """Return the compact action space exposed by project robosuite tasks.

    Args:
        yaw: Whether the policy controls end-effector yaw.
        gripper: Whether the policy controls the gripper.

    Returns:
        Box space for ``[dx, dy, dz]`` plus optional yaw and gripper entries.
    """
    action_dim = 3
    if yaw:
        action_dim += 1
    if gripper:
        action_dim += 1

    return Box(low=-1.0, high=1.0, shape=(action_dim,), dtype=np.float32)


def transform_robosuite_action(yaw=False, gripper=False):
    """Expand a compact project action into robosuite's 7D OSC action.

    Robosuite expects ``[dx, dy, dz, roll, pitch, yaw, gripper]``. This project
    exposes translation, optional yaw at index 5, and optional gripper control.

    Args:
        yaw: Whether the compact action includes an end-effector yaw command.
        gripper: Whether the compact action includes a gripper command.

    Returns:
        Function that maps compact actions to 7D robosuite actions.
    """
    def _func(action):
        """Map one compact action to robosuite's 7D action format.

        Args:
            action: Compact action array.

        Returns:
            Seven-dimensional action array for robosuite OSC control.
        """
        new_action = np.zeros(7)
        new_action[0:3] = action[0:3]
        if yaw:
            new_action[5] = action[3]
        if gripper:
            new_action[-1] = action[-1]
        return new_action
    return _func


def get_robosuite_obs_space(observation_space):
    """Return the observation space produced by `transform_robosuite_observation`.

    Args:
        observation_space: Original robosuite observation space.

    Returns:
        Observation space with image observations in channel-first layout.
    """
    new_obs_space = {}
    for k, space in observation_space.items():
        if len(space.shape) == 3:
            # Make obs space channel first.
            h, w, c = space.shape
            # Handle low/high as scalars or arrays.
            if np.isscalar(space.low) and np.isscalar(space.high):
                low, high = space.low, space.high
            else:
                low  = np.moveaxis(space.low,  -1, 0)
                high = np.moveaxis(space.high, -1, 0)
            space = Box(low=low, high=high, shape=(c, h, w), dtype=space.dtype)

        new_obs_space[k] = space
    return Dict(new_obs_space)


def transform_robosuite_observation(obs):
    """Convert robosuite observations into the project observation convention.

    robosuite renders images in the OpenGL convention (bottom row first). Image
    observations are flipped vertically so that they are upright, and moved
    from HWC to CHW layout.

    Args:
        obs: Raw observation dictionary from robosuite.

    Returns:
        Observation dictionary with transformed image observations.
    """
    new_obs = {}
    for k, v in obs.items():
        if len(v.shape) == 3:
            v = np.flipud(v)            # Flip vertically so the image is upright.
            v = np.moveaxis(v, -1, 0)   # Make it channel first.
        new_obs[k] = v
    return new_obs


def _default_egl_device():
    """Render on EGL device 0 when ``CUDA_VISIBLE_DEVICES`` is set but empty.

    robosuite takes the EGL device from ``MUJOCO_EGL_DEVICE_ID`` and otherwise
    from ``CUDA_VISIBLE_DEVICES``, and it fails on an empty value, which is the
    usual way to run PyTorch on the CPU. A ``MUJOCO_EGL_DEVICE_ID`` that is
    already set is kept, and nothing changes when ``CUDA_VISIBLE_DEVICES`` is
    unset or lists devices.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")


def _load_robosuite_env(
    env_class,
    env_kwargs,
    seed,
    control_gripper=False,
    control_yaw=True,
    render="auto",
):
    """Build one task with the project's robot, controller and wrappers.

    The robot is a Kinova3 arm with an OSC_POSE controller. The returned
    environment takes compact actions (see `transform_robosuite_action`),
    returns channel-first, upright images, and repeats each action for 8
    control steps (`FrameSkip`).

    Args:
        env_class: Task class.
        env_kwargs: Keyword arguments for ``env_class``; must contain
            ``observation_modes``, which are also the returned observation keys.
        seed: Seed of the task's random generator.
        control_gripper: Whether the action includes a gripper command.
        control_yaw: Whether the action includes a yaw command.
        render: See `make_env`.

    Returns:
        The wrapped Gymnasium environment.
    """
    _default_egl_device()

    # Set up controller.
    arm_controller_config = suite.load_part_controller_config(default_controller="OSC_POSE")
    arm_controller_config["output_min"] = OSC_OUTPUT_MIN
    arm_controller_config["output_max"] = OSC_OUTPUT_MAX
    arm_controller_config["kp"] = OSC_KP
    robot = "Kinova3"
    controller_config = refactor_composite_controller_config(
        arm_controller_config,
        robot,
        ["right"]
    )

    # Image-like observation modes in this repo include "view" in their names.
    observation_modes = env_kwargs.get("observation_modes", None)
    assert observation_modes is not None, "observation_modes must be specified in env_kwargs"

    if render == "auto":
        use_camera = any(["view" in mode for mode in observation_modes])
    else:
        use_camera = render

    # Set up environment.
    env_origin = env_class(
        robots=robot,
        controller_configs=controller_config,
        use_camera_obs=use_camera,
        has_offscreen_renderer=use_camera,
        has_renderer=False,
        reward_shaping=True,  # Use dense rewards.
        control_freq=20,
        hard_reset=False,
        camera_names="agentview",
        render_camera="frontview",
        camera_heights=128,
        camera_widths=128,
        camera_depths=True,
        seed=seed,
        **env_kwargs
    )

    env = GymWrapper(env_origin, keys=observation_modes, flatten_obs=False)
    env.metadata = env.env.metadata  # pass the metadata to the gym env
    env.render_mode = env.env.render_mode
    env = TransformAction(
        env,
        func=transform_robosuite_action(yaw=control_yaw, gripper=control_gripper),
        action_space=get_robosuite_action_space(yaw=control_yaw, gripper=control_gripper),
    )
    env = TransformObservation(
        env,
        func=transform_robosuite_observation,
        observation_space=get_robosuite_obs_space(env.observation_space),
    )
    env = FrameSkip(env, skip=8, render=render is True)
    return env


def make_env(task, env_kwargs, seed, render="auto"):
    """Build one task of the paper; the `EnvSpec` of each task calls this.

    Args:
        task: ``"drawer_close"``, ``"drawer_open"``, ``"cube_drop"`` or
            ``"hammer_lift"``.
        env_kwargs: Keyword arguments for the task class; must contain
            ``observation_modes``.
        seed: Seed of the task's random generator.
        render: ``"auto"`` turns the camera on when an observation mode contains
            ``"view"``. True or False forces it on or off; True also returns the
            frames hidden by frame skipping in ``info``.

    Returns:
        The wrapped Gymnasium environment.
    """
    # Import only the requested task. Building one task then never imports
    # another; in particular, the Cube Dropping and Hammer Lifting tasks do not
    # load the drawer tasks, which are under the NVIDIA Source Code License
    # (non-commercial use only, see THIRD_PARTY_NOTICES.md).
    if task == "drawer_close":
        from envs.robosuite.tasks.drawer_close import DrawerClose as env_class
        control_gripper = False
        control_yaw = True
    elif task == "drawer_open":
        from envs.robosuite.tasks.drawer_open import DrawerOpen as env_class
        control_gripper = False
        control_yaw = True
    elif task == "cube_drop":
        from envs.robosuite.tasks.cube_drop import CubeDrop as env_class
        control_gripper = True
        control_yaw = False
    elif task == "hammer_lift":
        from envs.robosuite.tasks.hammer_lift import HammerLift as env_class
        control_gripper = True
        control_yaw = True
    else:
        raise ValueError(f"task '{task}' is not supported")

    return _load_robosuite_env(
        env_class,
        env_kwargs=env_kwargs,
        seed=seed,
        control_gripper=control_gripper,
        control_yaw=control_yaw,
        render=render,
    )
