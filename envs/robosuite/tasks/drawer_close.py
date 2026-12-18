# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].
#
# Derived from MimicGen (https://github.com/NVlabs/mimicgen,
# mimicgen/envs/robosuite/mug_cleanup.py) and modified by the MIRROR authors
# (2025-2026). Distributed under the NVIDIA Source Code License (non-commercial
# use only); full text: licenses/LICENSE-NVIDIA-MimicGen.txt.
# The MIT License in the repository root does not apply to this file.
# Parts of this file follow robosuite v1.5.1 environment templates
# (MIT License, licenses/LICENSE-robosuite.txt).

"""Drawer Closing task: push an open drawer closed."""

from copy import deepcopy
import numpy as np

from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import CustomMaterial, add_material
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.placement_samplers import SequentialCompositeSampler, UniformRandomSampler

from envs.robosuite.tasks.base import BaseEnv
from envs.robosuite.objects.drawer import DrawerObject


class DrawerClose(BaseEnv):
    """
    Drawer manipulation task where the robot closes a partially open drawer.

    This environment adds drawer placement, drawer state bookkeeping, and
    drawer-specific observables on top of `BaseEnv`.
    """

    def __init__(
        self,
        robots,
        observation_modes,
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
        horizon=1000,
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
        drawer_init_open_range=(0.9, 0.9),
        task_names=["all"],
        task_weights=None,
    ):
        """Initialize the task.

        ``observation_modes`` lists the observation keys that the environment
        loader exposes. ``drawer_init_open_range`` is the ``(low, high)`` range
        of the initial opening fraction (0 closed, 1 fully open). The other
        arguments are documented in `BaseEnv`.
        """
        self._observation_modes = observation_modes
        self._drawer_max_out_dist = 0.135  # Drawer joint position when fully open.
        self._drawer_init_open_range = drawer_init_open_range
        self._drawer_init_out_dist = None  # Set during reset.
        self._episode_ever_success = False
        self._num_success = 0
        self._task_yaw_angle = 0.0  # Set during reset.

        super().__init__(
            robots=robots,
            env_configuration=env_configuration,
            controller_configs=controller_configs,
            gripper_types=gripper_types,
            initialization_noise=initialization_noise,
            table_full_size=table_full_size,
            table_friction=table_friction,
            use_camera_obs=use_camera_obs,
            use_object_obs=use_object_obs,
            reward_scale=reward_scale,
            reward_shaping=reward_shaping,
            placement_initializer=placement_initializer,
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
            camera_position=camera_position,
            camera_lookat=camera_lookat,
            camera_roll=camera_roll,
            camera_fovy_deg=camera_fovy_deg,
            renderer=renderer,
            renderer_config=renderer_config,
            render_mode=render_mode,
            robot_safe_zone=robot_safe_zone,
            terminate_when_success=terminate_when_success,
            task_names=task_names,
            task_weights=task_weights,
            seed=seed,
        )

    def _drawer_out_dist(self):
        """Return how far the drawer is pulled out, in meters (0 when closed)."""
        return float(-self.sim.data.qpos[self.drawer_qpos_addr])

    def _drawer_out_percent(self):
        """Return the opening fraction (0 closed, 1 fully open)."""
        percent = self._drawer_out_dist() / self._drawer_max_out_dist
        return percent

    def reward_components(self, action=None):
        """Compute the named reward terms stored in ``info`` at every step.

        Args:
            action: Action applied in this step, or None.

        Returns:
            dict: ``r_reach``, ``r_close``, ``r_yaw`` (gripper-handle yaw
            alignment) and ``r_action`` (negative mean squared action).
        """
        # Reaching term.
        handle_pos = np.array(self.sim.data.get_site_xpos("DrawerObject_handle_site"))
        handle_pos += self.table_offset
        gripper_pos = self._gripper_pos(self.robots[0].gripper)
        dist = min([np.linalg.norm(x - handle_pos) for x in gripper_pos])
        r_reach = 1.0 - np.tanh(10.0 * dist)

        # Drawer closing progress.
        r_close = 1.0 - np.tanh(1.0 * self._drawer_out_percent())

        # Yaw alignment term.
        yaw_diff = self._gripper_to_target_yaw(
                gripper=self.robots[0].gripper,
                target="DrawerObject_handle_site",
                target_type="site",
                return_distance=False,
            )
        r_yaw = np.cos(yaw_diff) ** 2

        # Action penalty.
        if action is not None:
            r_action = -np.mean(action ** 2)
        else:
            r_action = 0.0

        return {
            "r_reach": float(r_reach),
            "r_close": float(r_close),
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

            # Reaching term.
            reward += 0.5 * r_dict["r_reach"]

            # Drawer closing progress.
            reward += 0.5 * r_dict["r_close"]

            # Yaw alignment term.
            reward *= r_dict["r_yaw"]

        # Optional scaling.
        if self.reward_scale is not None:
            reward *= self.reward_scale / 2.25

        return float(reward)

    def _load_model(self):
        """
        Loads an xml model, puts it in self.model
        """
        super()._load_model()

        # Adjust base pose accordingly.
        xpos = self.robot_offset - self.table_offset
        self.robots[0].robot_model.set_base_xpos(xpos)

        # Load model for table top workspace.
        mujoco_arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )

        # Arena always gets set to zero origin.
        mujoco_arena.set_origin([0, 0, 0])

        # Place the agentview camera.
        self._configure_agentview_camera(mujoco_arena)

        # Initialize objects of interest.
        self._get_drawer_model()

        objects = [self.drawer]

        # Create placement initializer.
        self._get_placement_initializer()

        # Task includes arena, robot, and objects of interest.
        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=objects,
        )

    def _get_drawer_model(self):
        """
        Allow subclasses to override which drawer to use - should load into @self.drawer.
        """

        # Create drawer object.
        tex_attrib = {
            "type": "cube"
        }
        mat_attrib = {
            "texrepeat": "1 1",
            "specular": "0.4",
            "shininess": "0.1"
        }
        redwood = CustomMaterial(
            texture="WoodRed",
            tex_name="redwood",
            mat_name="MatRedWood",
            tex_attrib=tex_attrib,
            mat_attrib=mat_attrib,
        )
        ceramic = CustomMaterial(
            texture="Ceramic",
            tex_name="ceramic",
            mat_name="MatCeramic",
            tex_attrib=tex_attrib,
            mat_attrib=mat_attrib,
        )
        lightwood = CustomMaterial(
            texture="WoodLight",
            tex_name="lightwood",
            mat_name="MatLightWood",
            tex_attrib={"type": "cube"},
            mat_attrib={"texrepeat": "3 3", "specular": "0.4","shininess": "0.1"}
        )
        self.drawer = DrawerObject(name="DrawerObject")
        obj_body = self.drawer
        for material in [redwood, ceramic, lightwood]:
            tex_element, mat_element, _, used = add_material(root=obj_body.worldbody,
                                                             naming_prefix=obj_body.naming_prefix,
                                                             custom_material=deepcopy(material))
            obj_body.asset.append(tex_element)
            obj_body.asset.append(mat_element)

    def reset(self):
        """Sample the task yaw and the initial wrist yaw for the new episode, then reset.

        Returns:
            The initial observation.
        """
        self._task_yaw_angle = self._sample_task_yaw_angle()

        if np.mean(self._drawer_init_open_range) < 0.5:
            # Drawer open task.
            self.robot_initial_yaw = self._task_yaw_angle + self.rng.uniform(-0.3 * np.pi, 0.3 * np.pi)
        else:
            # Drawer close task.
            self.robot_initial_yaw = self._task_yaw_angle + 0.5 * np.pi + self.rng.uniform(-0.3 * np.pi, 0.3 * np.pi)

        return super().reset()

    def _get_initial_placement_bounds(self):
        """
        Internal function to get bounds for randomization of initial placements of objects (e.g.
        what happens when env.reset is called). Should return a dictionary with the following
        structure:
            object_name
                x: 2-tuple for low and high values for uniform sampling of x-position
                y: 2-tuple for low and high values for uniform sampling of y-position
                z_rot: 2-tuple for low and high values for uniform sampling of z-rotation
                reference: np array of shape (3,) for reference position in world frame (assumed to be static and not change)
        """
        xr = 0.01
        yr = 0.01
        z_rot_r = 0.01 * np.pi
        return dict(
            drawer=dict(
                x=(-0.0-xr, -0.0+xr),
                y=(0.3-yr, 0.3+yr),
                z_rot=(-z_rot_r, z_rot_r),
                reference=self.table_offset,
            )
        )

    def _get_placement_initializer(self):
        """Get placement initializer."""
        bounds = self._get_initial_placement_bounds()

        self.placement_initializer = SequentialCompositeSampler(name="ObjectSampler")
        self.placement_initializer.append_sampler(
            sampler=UniformRandomSampler(
                name="DrawerSampler",
                mujoco_objects=self.drawer,
                x_range=bounds["drawer"]["x"],
                y_range=bounds["drawer"]["y"],
                rotation=bounds["drawer"]["z_rot"],
                rotation_axis='z',
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=bounds["drawer"]["reference"],
                z_offset=0.03,
            )
        )

    def _setup_references(self):
        """
        Sets up references to important components. A reference is typically an
        index or a list of indices that point to the corresponding elements
        in a flatten array, which is how MuJoCo stores physical simulation data.
        """
        super()._setup_references()

        # Additional object references for this env.
        self.obj_body_id = dict(
            drawer=self.sim.model.body_name2id(self.drawer.root_body),
        )
        self.drawer_qpos_addr = self.sim.model.get_joint_qpos_addr(self.drawer.joints[0])
        self.drawer_bottom_geom_id = self.sim.model.geom_name2id("DrawerObject_drawer_bottom")

    def _reset_internal(self):
        """
        Resets simulation internal configurations.
        """
        super()._reset_internal()

        # Reset all object positions using initializer sampler if we're not directly loading from an XML.
        if not self.deterministic_reset:

            # Sample from the placement initializer for all objects.
            object_placements = self.placement_initializer.sample()

            # Loop through all objects and reset their positions.
            for obj_pos, obj_quat, obj in object_placements.values():
                if obj is self.drawer:
                    # Object is a fixture; set pose in model.
                    body_id = self.sim.model.body_name2id(obj.root_body)
                    obj_pos_to_set = np.array(obj_pos)
                    obj_pos_to_set[2] = 0.805  # Hard-code the z-value so it lies on the table surface.
                    self.sim.model.body_pos[body_id] = obj_pos_to_set
                    self.sim.model.body_quat[body_id] = obj_quat
                else:
                    # Object has a free joint; use it to set pose.
                    self.sim.data.set_joint_qpos(obj.joints[0], np.concatenate([np.array(obj_pos), np.array(obj_quat)]))

        # Reset internal values.
        self._episode_ever_success = False

        # Rotate the drawer around the robot base.
        self.rotate_static_object(
            object=self.drawer,
            rotation_point=[-0.0, 0, 0],
            yaw_angle=self._task_yaw_angle
        )
        # Set the initial opening from drawer_init_open_range (fractions of the full travel).
        assert np.all(np.array(self._drawer_init_open_range) >= 0.0), "Drawer init open range should be within [0, 1]!"
        assert np.all(np.array(self._drawer_init_open_range) <= 1.0), "Drawer init open range should be within [0, 1]!"
        self._drawer_init_out_dist = self.rng.uniform(*self._drawer_init_open_range) * self._drawer_max_out_dist
        self.sim.data.qpos[self.drawer_qpos_addr] = -self._drawer_init_out_dist
        self.sim.forward()

    def _setup_observables(self):
        """
        Sets up observables to be used for this environment. Creates object-based observables if enabled

        Returns:
            OrderedDict: Dictionary mapping observable names to its corresponding Observable object
        """
        observables = super()._setup_observables()

        # Low-level object information.
        if self.use_object_obs:
            sensors = []
            names = []
            actives = []

            # Sensor for robot EEF position.
            s, n = self._create_eef_pos_sensor()
            sensors.append(s)
            names.append(n)
            actives.append(True)

            # Sensor for robot EEF yaw.
            s, n = self._create_eef_yaw_sensor()
            sensors.append(s)
            names.append(n)
            actives.append(True)

            # Sensor for drawer yaw.
            s, n = self._create_obj_yaw_sensor("drawer")
            sensors.append(s)
            names.append(n)
            actives.append(True)

            # Add sensor for drawer handle position.
            @sensor(modality="object")
            def drawer_handle_pos(obs_cache):
                """Handle position relative to the table origin."""
                try:
                    target_pos = self.sim.data.get_site_xpos("DrawerObject_handle_site")
                    target_pos -= self.table_offset
                except Exception as e:
                    print(f"[Error] Failed to get drawer handle position: {e}")
                    target_pos = np.zeros(3)

                obs_cache["drawer_handle_pos"] = np.array(target_pos, dtype=np.float32)
                return obs_cache["drawer_handle_pos"]
            sensors.append(drawer_handle_pos)
            names.append("drawer_handle_pos")
            actives.append(True)

            # Add sensor for drawer opening percentage.
            @sensor(modality="object")
            def drawer_open_percent(obs_cache):
                """Opening fraction (0 closed, 1 fully open)."""
                percent = self._drawer_out_percent()
                obs_cache["drawer_open_percent"] = np.array([percent], dtype=np.float32)
                return obs_cache["drawer_open_percent"]
            sensors.append(drawer_open_percent)
            names.append("drawer_open_percent")
            actives.append(True)

            # Add sensor for the task yaw angle.
            s, n = self._create_task_yaw_sensor()
            sensors.append(s)
            names.append(n)
            actives.append(True)

            # Register all base sensors first.
            for name, s, active in zip(names, sensors, actives):
                observables[name] = Observable(
                    name=name,
                    sensor=s,
                    sampling_rate=self.control_freq,
                    active=active,
                )

        self._obs_registered = True

        return observables

    def _check_success(self):
        """
        Check if task is complete.
        """
        # Check for closed drawer.
        open_percent = self._drawer_out_percent()
        drawer_closed = open_percent < 0.05  # Less than 5% open.

        if not self._episode_ever_success and drawer_closed:
            self._num_success += 1
            self._episode_ever_success = True

        return drawer_closed
