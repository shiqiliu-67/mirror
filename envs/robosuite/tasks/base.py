# Copyright (c) 2025-2026 The MIRROR authors. MIT License.
# Portions adapted from robosuite v1.5.1 environment templates
# (robosuite/environments/base.py, robosuite/environments/manipulation/manipulation_env.py),
# Copyright (c) 2022 Stanford Vision and Learning Lab and UT Robot Perception and
# Learning Lab. MIT License (licenses/LICENSE-robosuite.txt).

"""Shared base environment for the robosuite tasks."""

import numpy as np
from scipy.spatial.transform import Rotation as R

from robosuite.models.base import MujocoModel
from robosuite.models.grippers import GripperModel
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.utils.observables import sensor
import robosuite.utils.transform_utils as T

from envs.robosuite.camera import extrinsic_from_lookat


class BaseEnv(ManipulationEnv):
    """
    Shared robosuite manipulation base environment for this project.

    This class extends `ManipulationEnv` with project-specific defaults and
    utilities:

    - tabletop / robot placement defaults
    - task name and task-weight bookkeeping
    - optional end-effector safe-zone action clipping
    - look-at placement of the agentview camera
    - reusable observable factories for object and robot features

    The class is intentionally task-agnostic. Subclasses are expected to
    implement task-specific reward logic and success checks.

    Args:
        robots (str or list of str): Specification for specific robot arm(s) to be instantiated within this env
            (e.g: "Sawyer" would generate one arm; ["Panda", "Panda", "Sawyer"] would generate three robot arms)
            Note: Must be a single single-arm robot!

        seed (int): Random seed forwarded to the underlying robosuite environment.

        env_configuration (str): Specifies how to position the robots within the environment (default is "default").
            For most single arm environments, this argument has no impact on the robot setup.

        controller_configs (str or list of dict): If set, contains relevant controller parameters for creating a
            custom controller. Else, uses the default controller for this specific task. Should either be single
            dict if same controller is to be used for all robots or else it should be a list of the same length as
            "robots" param

        gripper_types (str or list of str): type of gripper, used to instantiate
            gripper models from gripper factory. Default is "default", which is the default grippers(s) associated
            with the robot(s) the 'robots' specification. None removes the gripper, and any other (valid) model
            overrides the default gripper. Should either be single str if same gripper type is to be used for all
            robots or else it should be a list of the same length as "robots" param

        initialization_noise (dict or list of dict): Dict containing the initialization noise parameters.
            The expected keys and corresponding value types are specified below:

            :`'magnitude'`: The scale factor of uni-variate random noise applied to each of a robot's given initial
                joint positions. Setting this value to `None` or 0.0 results in no noise being applied.
                If "gaussian" type of noise is applied then this magnitude scales the standard deviation applied,
                If "uniform" type of noise is applied then this magnitude sets the bounds of the sampling range
            :`'type'`: Type of noise to apply. Can either specify "gaussian" or "uniform"

            Should either be single dict if same noise value is to be used for all robots or else it should be a
            list of the same length as "robots" param

            :Note: Specifying "default" will automatically use the default noise settings.
                Specifying None will automatically create the required dict with "magnitude" set to 0.0.

        table_full_size (3-tuple): x, y, and z dimensions of the table.

        table_friction (3-tuple): the three mujoco friction parameters for
            the table.

        use_camera_obs (bool): if True, every observation includes rendered image(s)

        use_object_obs (bool): if True, include task-specific object information
            in the observation.

        reward_scale (None or float): Scales the normalized reward function by the amount specified.
            If None, environment reward remains unnormalized

        reward_shaping (bool): if True, use dense rewards.

        placement_initializer (ObjectPositionSampler): Optional object placement
            sampler used by subclasses during reset / model setup.

        has_renderer (bool): If true, render the simulation state in
            a viewer instead of headless mode.

        has_offscreen_renderer (bool): True if using off-screen rendering

        render_camera (str): Name of camera to render if `has_renderer` is True. Setting this value to 'None'
            will result in the default angle being applied, which is useful as it can be dragged / panned by
            the user using the mouse

        render_collision_mesh (bool): True if rendering collision meshes in camera. False otherwise.

        render_visual_mesh (bool): True if rendering visual meshes in camera. False otherwise.

        render_gpu_device_id (int): corresponds to the GPU device id to use for offscreen rendering.
            Defaults to -1, in which case the device will be inferred from environment variables
            (GPUS or CUDA_VISIBLE_DEVICES).

        control_freq (float): how many control signals to receive in every second. This sets the amount of
            simulation time that passes between every action input.

        lite_physics (bool): Whether to optimize for mujoco forward and step calls to reduce total simulation overhead.
            Set to False to preserve backward compatibility with datasets collected in robosuite <= 1.4.1.

        horizon (int): Every episode lasts for exactly @horizon timesteps.

        ignore_done (bool): True if never terminating the environment (ignore @horizon).

        hard_reset (bool): If True, re-loads model, sim, and render object upon a reset call, else,
            only calls sim.reset and resets all robosuite-internal variables

        camera_names (str or list of str): name of camera to be rendered. Should either be single str if
            same name is to be used for all cameras' rendering or else it should be a list of cameras to render.

            :Note: At least one camera must be specified if @use_camera_obs is True.

            :Note: To render all robots' cameras of a certain type (e.g.: "robotview" or "eye_in_hand"), use the
                convention "all-{name}" (e.g.: "all-robotview") to automatically render all camera images from each
                robot's camera list).

        camera_heights (int or list of int): height of camera frame. Should either be single int if
            same height is to be used for all cameras' frames or else it should be a list of the same length as
            "camera names" param.

        camera_widths (int or list of int): width of camera frame. Should either be single int if
            same width is to be used for all cameras' frames or else it should be a list of the same length as
            "camera names" param.

        camera_depths (bool or list of bool): True if rendering RGB-D, and RGB otherwise. Should either be single
            bool if same depth setting is to be used for all cameras or else it should be a list of the same length as
            "camera names" param.

        camera_segmentations (None or str or list of str or list of list of str): Camera segmentation(s) to use
            for each camera. Valid options are:

                `None`: no segmentation sensor used
                `'instance'`: segmentation at the class-instance level
                `'class'`: segmentation at the class level
                `'element'`: segmentation at the per-geom level

            If not None, multiple types of segmentations can be specified. A [list of str / str or None] specifies
            [multiple / a single] segmentation(s) to use for all cameras. A list of list of str specifies per-camera
            segmentation setting(s) to use.

        camera_position (sequence[float] or None): Position of the agentview
            camera relative to the table origin, used with `camera_lookat`.

        camera_lookat (sequence[float] or None): Point the agentview camera
            looks at, relative to the table origin.

        camera_roll (float): Roll angle in radians of the look-at camera.

        camera_fovy_deg (float or None): Optional camera vertical field of view.

        renderer (str): robosuite renderer name.

        renderer_config (dict or None): Options passed to the robosuite renderer.

        render_mode (str): Render mode metadata stored on the environment.

        robot_safe_zone (str or tuple): Allowed workspace bounds for the
            end-effector relative to `self.robot_offset`. If provided explicitly,
            it must be three `(min, max)` pairs for x / y / z.

        terminate_when_success (bool): Whether a successful state should end the
            episode immediately.

        task_names (tuple[str, ...]): Names of the tasks represented by this
            environment instance.

        task_weights (sequence[float] or None): Sampling / weighting values
            aligned with `task_names`. If omitted, tasks are weighted uniformly.

    Raises:
        AssertionError: [Invalid number of robots specified]
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    def __init__(
        self,
        robots,
        seed,
        env_configuration="default",
        controller_configs=None,
        gripper_types="default",
        initialization_noise="default",
        table_full_size="default",
        table_friction="default",
        use_camera_obs=True,
        use_object_obs=True,
        reward_scale=1.0,
        reward_shaping=False,
        placement_initializer=None,
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="frontview",
        render_collision_mesh=False,
        render_visual_mesh=True,
        render_gpu_device_id=-1,
        control_freq=20,
        lite_physics=True,
        horizon=200,
        ignore_done=False,
        hard_reset=False,
        camera_names="agentview",
        camera_heights=128,
        camera_widths=128,
        camera_depths=True,
        camera_segmentations=None,  # {None, instance, class, element}.
        camera_position=None,
        camera_lookat=None,
        camera_roll=0.0,
        camera_fovy_deg=None,
        renderer="mjviewer",
        renderer_config=None,
        render_mode="rgb_array",
        robot_safe_zone="default",
        terminate_when_success=True,
        task_names=("all",),
        task_weights=None,
    ):
        """Initialize the environment; the arguments are documented on the class."""
        self.render_mode = render_mode

        # Settings for table top.
        self.table_full_size = (3.0, 3.0, 0.05) if table_full_size == "default" else table_full_size
        self.table_friction = (1.0, 5e-3, 1e-4) if table_friction == "default" else table_friction
        self.table_offset = np.array((0, 0, 0.8))
        self.robot_offset = np.array((-0.433, 0, 0.67))
        self.robot_initial_joint_pos = [
            -0.03056562,
            0.37420627,
            -0.04754086,
            1.80579852,
            0.02315096,
            0.94705386,
            -1.65986341
        ]
        self.robot_initial_yaw = 0.0
        self._task_names = task_names
        self._task_weights = self._normalize_task_weights(task_names, task_weights)

        # Reward configuration.
        self.reward_scale = reward_scale
        self.reward_shaping = reward_shaping

        # Whether to use ground-truth object states.
        self.use_object_obs = use_object_obs

        # Object placement initializer.
        self.placement_initializer = placement_initializer

        # EEF safe zone.
        self.robot_safe_zone = self._validate_robot_safe_zone(robot_safe_zone)

        # Terminate when successful (no terminal when training, terminal when collecting data).
        self.terminate_when_success = terminate_when_success

        # Record if the env has ever been success in current episode.
        self._step_till_success = 0
        self._ever_success = False

        # Camera pose from the look-at parameters.
        pos_world, quat_wxyz = self._resolve_camera_pose(
            camera_position=camera_position,
            camera_lookat=camera_lookat,
            camera_roll=camera_roll,
        )

        # Build camera param dict.
        self.camera_param = {}
        if pos_world is not None:
            self.camera_param["pos"] = np.array(pos_world, dtype=float)
            self.camera_param["pos"] += self.table_offset
        if quat_wxyz is not None:
            self.camera_param["quat"] = np.array(quat_wxyz, dtype=float)
        if camera_fovy_deg is not None:
            self.camera_param["camera_attribs"] = {"fovy": str(camera_fovy_deg)}

        # Whether to log camera reset info (only once).
        self.log_camera_reset = True

        super().__init__(
            robots=robots,
            seed=seed,
            env_configuration=env_configuration,
            controller_configs=controller_configs,
            base_types="default",
            gripper_types=gripper_types,
            initialization_noise=initialization_noise,
            use_camera_obs=use_camera_obs,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            render_camera=render_camera,
            render_collision_mesh=render_collision_mesh,
            render_visual_mesh=render_visual_mesh,
            render_gpu_device_id=render_gpu_device_id,
            control_freq=control_freq,
            lite_physics=lite_physics,
            horizon=horizon,
            ignore_done=ignore_done,
            hard_reset=hard_reset,
            camera_names=camera_names,
            camera_heights=camera_heights,
            camera_widths=camera_widths,
            camera_depths=camera_depths,
            camera_segmentations=camera_segmentations,
            renderer=renderer,
            renderer_config=renderer_config,
        )

    def get_task_names(self):
        """Return the task names that the task yaw is sampled from."""
        return self._task_names

    def get_task_weights(self):
        """Return the normalized sampling weights of the task names."""
        return self._task_weights

    def set_task_names(self, task_names):
        """Set the task names and reset their weights to uniform.

        Args:
            task_names: Task names, such as ``"all"`` or a quadrant name.
        """
        self._task_names = task_names
        self._task_weights = self._normalize_task_weights(task_names, None)

    def set_task_weights(self, task_weights):
        """Set the sampling weights of the current task names.

        Args:
            task_weights: One non-negative weight per task name.
        """
        self._task_weights = self._normalize_task_weights(self._task_names, task_weights)

    @staticmethod
    def _normalize_task_weights(task_names, task_weights):
        """Return task weights that sum to one (uniform when ``task_weights`` is None).

        Args:
            task_names: Task names.
            task_weights: One weight per task name, or None.

        Returns:
            Array of normalized weights.
        """
        if len(task_names) == 0:
            raise ValueError("task_names must contain at least one task.")

        weights = np.ones(len(task_names), dtype=float) if task_weights is None else np.array(task_weights, dtype=float)
        if len(weights) != len(task_names):
            raise ValueError("task_weights must have the same length as task_names.")

        weight_sum = np.sum(weights)
        if weight_sum <= 0:
            raise ValueError("task_weights must sum to a positive value.")

        return weights / weight_sum

    @staticmethod
    def _validate_robot_safe_zone(robot_safe_zone):
        """Return the default safe zone, or check a user-provided one.

        Args:
            robot_safe_zone: ``"default"`` or three ``(min, max)`` pairs.

        Returns:
            Three ``(min, max)`` bounds for x, y and z.
        """
        if robot_safe_zone == "default":
            return ((0.25, 0.65), (-0.3, 0.3), (0.02, 0.3))

        assert len(robot_safe_zone) == 3, "robot_safe_zone should be a tuple of 3 (min, max) pairs!"
        assert all(len(axis_bounds) == 2 for axis_bounds in robot_safe_zone), (
            "robot_safe_zone should be a tuple of 3 (min, max) pairs!"
        )
        assert all(axis_bounds[0] < axis_bounds[1] for axis_bounds in robot_safe_zone), (
            "robot_safe_zone min value should be less than max value!"
        )
        return robot_safe_zone

    def _resolve_camera_pose(self, camera_position, camera_lookat, camera_roll):
        """Compute the agentview camera pose from the look-at parameters.

        Args:
            camera_position: Camera position relative to the table origin, or None.
            camera_lookat: Look-at point relative to the table origin, or None.
            camera_roll: Camera roll in radians.

        Returns:
            Tuple ``(position, quaternion_wxyz)``, or ``(None, None)`` to keep
            robosuite's default camera.
        """
        if camera_position is not None and camera_lookat is not None:
            print("Loading camera extrinsics from given lookat parameters.")
            extrinsics = extrinsic_from_lookat(
                camera_pos=camera_position,
                target_pos=camera_lookat,
                roll=camera_roll,
                up_world=[0, 0, -1],
            )
            return self.get_camera_pose(extrinsics)

        print("No camera look-at parameters given; using the default agentview camera.")
        return None, None

    def _configure_agentview_camera(self, mujoco_arena):
        """Apply the configured pose and field of view to the agentview camera.

        Args:
            mujoco_arena: Arena that holds the agentview camera.
        """
        if self.log_camera_reset:
            print(f"Setting camera params for {self.__class__.__name__}...")
        self.set_camera_param(
            mujoco_arena,
            camera_name="agentview",
            camera_param=self.camera_param,
            log=self.log_camera_reset,
        )
        self.log_camera_reset = False

    def _sample_task_yaw_angle(self):
        """Sample the task yaw (radians) for the next episode.

        A task name is drawn with the task weights; the yaw is then drawn
        uniformly from the quadrants that this task name allows.

        Returns:
            Task yaw angle in radians.
        """
        task_name = self.rng.choice(self._task_names, p=self._task_weights)
        task_quadrants = {
            "top-right": (0,),
            "top-left": (1,),
            "bottom-left": (2,),
            "bottom-right": (3,),
            "top": (0, 1),
            "bottom": (2, 3),
            "right": (0, 3),
            "left": (1, 2),
            "all": (0, 1, 2, 3),
        }

        try:
            quadrant_choices = task_quadrants[task_name]
        except KeyError as exc:
            raise ValueError(f"Unknown task name: {task_name}") from exc

        # Quadrants are ordered counterclockwise:
        # 0: top-right, 1: top-left, 2: bottom-left, 3: bottom-right.
        quadrant = self.rng.choice(quadrant_choices)
        quadrant_start = quadrant * 0.5 * np.pi
        return self.rng.uniform(quadrant_start, quadrant_start + 0.5 * np.pi)

    def _create_task_yaw_sensor(self, modality="object"):
        """Create a sensor that reports the task yaw sampled at reset.

        Args:
            modality: robosuite observable modality.

        Returns:
            Tuple of the sensor function and the observable name.
        """
        @sensor(modality=modality)
        def task_yaw_angle(obs_cache):
            obs_cache["task_yaw_angle"] = np.array([self._task_yaw_angle], dtype=np.float32)
            return obs_cache["task_yaw_angle"]

        return task_yaw_angle, "task_yaw_angle"

    def reward(self, action=None):
        """Return the task reward; implemented by each task."""
        raise NotImplementedError

    def _check_success(self):
        """Return whether the task is solved; implemented by each task."""
        raise NotImplementedError

    def edit_model_xml(self, xml_str):
        """Return the model XML unchanged.

        robosuite's default implementation rewrites mesh and texture paths that
        contain a ``robosuite`` directory (this repository keeps its assets under
        ``envs/robosuite/``) and re-serializes the XML. Returning the string as
        is keeps the compiled model exactly as built.

        Args:
            xml_str: MJCF model as a string.

        Returns:
            The same string.
        """
        return xml_str

    def reset(self):
        """Reset the episode from the initial joint configuration.

        The last joint is offset by ``robot_initial_yaw``, which the tasks set
        before calling this method.

        Returns:
            The initial observation.
        """
        joint_pose = np.array(self.robot_initial_joint_pos)
        joint_pose[-1] += self.robot_initial_yaw
        joint_pose = (joint_pose + np.pi) % (2 * np.pi) - np.pi  # Wrap to [-pi, pi].
        self.robots[0].init_qpos = joint_pose
        return super().reset()

    def reward_components(self, action=None):
        """Return the named reward terms stored in ``info``; implemented by each task."""
        raise NotImplementedError

    def step(self, action):
        """Step the simulation and add reward terms and success to ``info``.

        Action components that would move the end-effector further outside the
        safe zone are set to zero first.

        Args:
            action: Action array in robosuite's format.

        Returns:
            Tuple ``(obs, reward, done, info)``.
        """
        # Limit the eef position in safe area.
        gripper = self.robots[0].gripper
        if isinstance(gripper, dict):
            gripper = gripper['right']
        eef_pose = self.sim.data.get_site_xpos(gripper.important_sites["grip_site"]).copy()
        robot_eef_pose = eef_pose - self.robot_offset

        # Check and modify action to ensure eef in safe zone.
        for i in range(3):
            if robot_eef_pose[i] < self.robot_safe_zone[i][0] and action[i] < 0:
                action[i] = 0
            elif robot_eef_pose[i] > self.robot_safe_zone[i][1] and action[i] > 0:
                action[i] = 0

        # Take a step in the underlying env.
        obs, reward, done, info = super().step(action)

        # Get reward components.
        r_dict = self.reward_components(action)
        info["reward_names"] = list(r_dict.keys())
        info["reward_values"] = list(r_dict.values())

        # Check success.
        success = self._check_success()
        info['success'] = success

        # Set done if success.
        if self.terminate_when_success and success:
            done = True

        # Process the observation.
        obs = self.process_obs(obs)

        # Return processed step result.
        return obs, reward, done, info

    def process_obs(self, obs):
        """Hook for post-processing observations; returns them unchanged."""
        return obs

    def render(self, mode="rgb_array", camera_name=None):
        """Render a 1280x720 RGB frame.

        Args:
            mode: Only ``"rgb_array"`` is supported.
            camera_name: Camera to render; defaults to ``render_camera``.

        Returns:
            Image array of shape ``(720, 1280, 3)``.
        """
        if mode == "rgb_array":
            camera_name = camera_name or self.render_camera
            image = self.sim.render(
                width=1280,
                height=720,
                camera_name=camera_name,
                depth=False
            )
            image = image[::-1, :, :]  # Flip image vertically.
            return image
        else:
            raise ValueError(f"mode '{mode}' is not recognized")

    @staticmethod
    def get_camera_pose(extrinsics):
        """Convert a world-to-camera extrinsic matrix into a MuJoCo camera pose.

        Args:
            extrinsics: 3x4 or 4x4 world-to-camera matrix in the OpenCV
                convention (``x_cam = R @ x_world + t``).

        Returns:
            Tuple of the camera position and its ``(w, x, y, z)`` quaternion,
            both in the world frame.
        """
        extrinsics = np.array(extrinsics)
        rot_world_to_cam = extrinsics[:3, :3].astype(np.float64)
        trans_world_to_cam = extrinsics[:3, 3].astype(np.float64)

        # Convert to MuJoCo pose.
        # Camera center in world (OpenCV convention world->cam: x_cam = rot_world_to_cam * x_w + trans_world_to_cam)
        cam_center_world = -rot_world_to_cam.T @ trans_world_to_cam.reshape(3)

        # Camera->world rotation in OpenCV basis.
        rot_cam_to_world_cv = rot_world_to_cam.T

        # Map OpenCV camera basis (+Z forward, +X right, +Y down) to MuJoCo camera basis.
        # (MuJoCo: +X right, +Y up, looking along -Z). Fixed axis flip on camera Y and Z.
        rot_cv_to_mujoco = np.diag([1.0, -1.0, -1.0])

        # Compose: rotation expressed in world, suitable for MuJoCo camera.
        rot_cam_to_world_mujoco = rot_cam_to_world_cv @ rot_cv_to_mujoco

        # Position.
        pos_world = cam_center_world.astype(float)

        # Quaternion (MuJoCo wants (w, x, y, z)).
        quat_xyzw = R.from_matrix(rot_cam_to_world_mujoco).as_quat()  # Returns (x, y, z, w).
        quat_wxyz = np.roll(quat_xyzw, 1)               # Convert to (w, x, y, z).
        quat_wxyz = quat_wxyz.astype(float)


        return pos_world, quat_wxyz


    @staticmethod
    def set_camera_param(mujoco_arena, camera_name: str, camera_param, log: bool = True):
        """Set a camera's pose and attributes in the arena.

        Args:
            mujoco_arena: Arena that holds the camera.
            camera_name: Camera name.
            camera_param: Keyword arguments for ``mujoco_arena.set_camera``
                (``pos``, ``quat``, ``camera_attribs``).
            log: Unused.
        """
        if camera_param is None:
            print("Camera parameters not found.")
            return

        # Set in MuJoCo.
        mujoco_arena.set_camera(
            camera_name=camera_name,
            **camera_param
        )

    def rotate_pos_quat(self, pos, quat, rotation_point, yaw_angle):
        """Rotate a pose about the vertical axis through ``rotation_point``.

        Args:
            pos: Position.
            quat: Orientation as a ``(w, x, y, z)`` quaternion.
            rotation_point: Point on the rotation axis.
            yaw_angle: Rotation angle in radians.

        Returns:
            Tuple of the rotated position and ``(w, x, y, z)`` quaternion.
        """
        pos = np.array(pos)
        quat = np.array(quat)
        quat = T.convert_quat(quat, to="xyzw")      # Convert to scipy format [x, y, z, w].

        # Rotate position around z-axis.
        relative_pos = pos - rotation_point
        rot_z = R.from_euler('z', yaw_angle)
        new_pos = rot_z.apply(relative_pos) + rotation_point

        # Compute new orientation.
        current_rot = R.from_quat(quat)
        new_rot = rot_z * current_rot
        new_quat = new_rot.as_quat()                # [x, y, z, w].
        new_quat_wxyz = T.convert_quat(new_quat, to="wxyz")

        return new_pos, new_quat_wxyz

    def rotate_static_object(self, object, rotation_point, yaw_angle):
        """
        Rotate an object around a point in space along the z-axis (robosuite 1.5 + MuJoCo 3.x).

        Args:
            object: robosuite MujocoObject instance (must have .root_body)
            rotation_point: np.ndarray (3,), world position to rotate around
            yaw_angle: float, radians around z-axis
        """
        # Validate body ID.
        body_id = self.sim.model.body_name2id(object.root_body)

        # Current global state.
        pos = self.sim.model.body_pos[body_id].copy()
        quat = self.sim.model.body_quat[body_id].copy()  # [w, x, y, z].

        # Rotate.
        new_pos, new_quat_wxyz = self.rotate_pos_quat(pos, quat, rotation_point, yaw_angle)

        # Apply new transform.
        self.sim.model.body_pos[body_id] = new_pos
        self.sim.model.body_quat[body_id] = new_quat_wxyz
        self.sim.forward()

        return new_pos, new_quat_wxyz

    def _gripper_pos(self, gripper):
        """Return the grip-site position of a gripper (a list for multi-arm dicts).

        Args:
            gripper: Gripper model, or a dict of them keyed by arm.

        Returns:
            Grip-site position in the world frame.
        """
        if isinstance(gripper, dict):
            assert all([isinstance(gripper[arm], GripperModel) for arm in gripper]), "Invalid gripper dict format!"
            # Get the min distance to the target if there are multiple arms.
            all_pos = list(
                [self._gripper_pos(gripper[arm]) for arm in gripper]
            )
            return all_pos

        # Get gripper and target positions.
        gripper_pos = self.sim.data.get_site_xpos(gripper.important_sites["grip_site"])
        return gripper_pos

    def _gripper_to_target_yaw(self, gripper, target, target_type="body", return_distance=False):
        """Return the yaw difference from the gripper to a target, wrapped to [-pi, pi].

        Args:
            gripper: Gripper model, or a dict of them keyed by arm.
            target: Target model or element name.
            target_type: ``"body"``, ``"site"`` or ``"geom"``, when ``target``
                is a name.
            return_distance: With several arms, pick the smallest difference
                instead of the smallest norm.

        Returns:
            Yaw difference in radians.
        """
        if isinstance(gripper, dict):
            assert all([isinstance(gripper[arm], GripperModel) for arm in gripper]), "Invalid gripper dict format!"
            # Get the min distance to the target if there are multiple arms.
            if return_distance:
                return min(
                    [self._gripper_to_target_yaw(gripper[arm], target, target_type, return_distance) for arm in gripper]
                )
            else:
                return min(
                    [self._gripper_to_target_yaw(gripper[arm], target, target_type, return_distance) for arm in gripper],
                    key=lambda x: np.linalg.norm(x),
                )

        # Get gripper and target positions.
        gripper_mat = self.sim.data.get_site_xmat(gripper.important_sites["grip_site"]).copy()
        gripper_yaw = R.from_matrix(gripper_mat).as_euler('xyz', degrees=False)[2]

        # If target is MujocoModel, grab the correct body as the target and find the target position
        if isinstance(target, MujocoModel):
            target_quat = self.sim.data.get_body_xquat(target.root_body).copy()  # [w, x, y, z].
        elif target_type == "body":
            target_quat = self.sim.data.get_body_xquat(target).copy()  # [w, x, y, z].
        elif target_type == "site":
            target_mat = self.sim.data.get_site_xmat(target).copy()
            target_quat = T.mat2quat(target_mat)
            target_quat = T.convert_quat(target_quat, to="wxyz")  # [w, x, y, z].
        else:
            target_quat = self.sim.data.get_geom_xquat(target).copy()  # [w, x, y, z].

        # Get target yaw.
        target_quat = T.convert_quat(target_quat, to="xyzw")  # [x, y, z, w].
        target_yaw = R.from_quat(target_quat).as_euler('xyz', degrees=False)[2]

        # Calculate distance.
        diff = target_yaw - gripper_yaw
        diff = (diff + np.pi) % (2 * np.pi) - np.pi  # Wrap to [-pi, pi].

        # Return appropriate value
        return diff

    def _create_obj_pos_sensor(self, obj_name, modality="object"):
        """Create a sensor that reports an object's position relative to the table origin."""
        @sensor(modality=modality)
        def obj_pos(obs_cache):
            pos = self.sim.data.body_xpos[self.obj_body_id[obj_name]].copy()
            pos -= self.table_offset
            obs_cache[f"{obj_name}_pos"] = pos
            return obs_cache[f"{obj_name}_pos"]

        return obj_pos, f"{obj_name}_pos"

    def _create_obj_yaw_sensor(self, obj_name, modality="object"):
        """Create a sensor that reports an object's yaw angle in radians."""
        @sensor(modality=modality)
        def obj_yaw(obs_cache):
            quat = self.sim.data.body_xquat[self.obj_body_id[obj_name]].copy()
            quat = T.convert_quat(quat, to="xyzw")  # Quat in mujoco is (w, x, y, z)
            yaw = R.from_quat(quat).as_euler('xyz', degrees=False)[2]
            obs_cache[f"{obj_name}_yaw"] = np.array([yaw])
            return obs_cache[f"{obj_name}_yaw"]

        return obj_yaw, f"{obj_name}_yaw"

    def _create_eef_pos_sensor(self, modality="robot"):
        """Create a sensor that reports the end-effector position relative to the table origin."""
        pf = self.robots[0].robot_model.naming_prefix

        @sensor(modality=modality)
        def eef_pos(obs_cache):
            eef_pose = (obs_cache.get(f"{pf}eef_pos", np.zeros(3)) - self.table_offset).copy()
            obs_cache[f"robot_eef_pos"] = eef_pose
            return obs_cache[f"robot_eef_pos"]

        return eef_pos, f"robot_eef_pos"

    def _create_eef_yaw_sensor(self, modality="robot"):
        """Create a sensor that reports the end-effector yaw angle in radians."""
        pf = self.robots[0].robot_model.naming_prefix

        @sensor(modality=modality)
        def eef_yaw(obs_cache):
            if f"{pf}eef_quat" not in obs_cache:
                yaw = np.array([0.0])
            else:
                quat = obs_cache[f"{pf}eef_quat"]  # This is already (x, y, z, w).
                yaw = R.from_quat(quat).as_euler('xyz', degrees=False)[2]
                yaw = np.array([yaw])

            obs_cache[f"robot_eef_yaw"] = yaw
            return obs_cache[f"robot_eef_yaw"]

        return eef_yaw, f"robot_eef_yaw"
