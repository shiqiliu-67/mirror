# Copyright (c) 2025-2026 The MIRROR authors. MIT License.
# Portions adapted from robosuite v1.5.1 environment templates
# (robosuite/environments/manipulation/lift.py),
# Copyright (c) 2022 Stanford Vision and Learning Lab and UT Robot Perception and
# Learning Lab. MIT License (licenses/LICENSE-robosuite.txt).

"""Hammer Lifting task: grasp a hammer and lift it off the table."""

import numpy as np

from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.observables import Observable
from robosuite.utils.placement_samplers import UniformRandomSampler

from envs.robosuite.tasks.base import BaseEnv
from envs.robosuite.objects.hammer import HammerObject


class HammerLift(BaseEnv):
    """
    Single-object lifting task where the robot picks up a hammer.

    This environment adds hammer-specific placement, task-conditioned yaw
    randomization, and hammer observables on top of `BaseEnv`.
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
        task_names=["all"],
        task_weights=None,
    ):
        """Initialize the task.

        ``observation_modes`` lists the observation keys that the environment
        loader exposes; the other arguments are documented in `BaseEnv`.
        """
        # Settings.
        self._observation_modes = observation_modes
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

    def reward_components(self, action):
        """
        Compute the named reward terms stored in ``info`` at every step.

        Args:
            action: Action applied in this step.

        Returns:
            dict: ``r_reach``, ``r_grasp``, ``r_lift`` and ``r_action``
            (negative action norm).
        """
        # Reaching is successful when the gripper site is close to the center of the hammer.
        hammer_pos = self.sim.data.body_xpos[self.obj_body_id['hammer']]
        gripper_pos = self._gripper_pos(self.robots[0].gripper)
        dist = min([np.linalg.norm(x - hammer_pos) for x in gripper_pos])
        r_reach = (1 - np.tanh(10.0 * dist))

        # Grasping reward.
        grasping_hammer = self._check_grasp(gripper=self.robots[0].gripper, object_geoms=self.hammer)
        r_grasp = 1.0 if grasping_hammer else 0.0

        # Lifting succeeds when the hammer is above the table top by a margin.
        hammer_height = hammer_pos[2]
        table_height = self.table_offset[2]
        lift_height = hammer_height - table_height
        r_lift = (1 - np.tanh(10.0 * lift_height))

        # Action penalty.
        r_action = - np.linalg.norm(action)

        return {
            'r_reach': r_reach,
            'r_grasp': r_grasp,
            'r_lift': r_lift,
            'r_action': r_action,
        }

    def reward(self, action=None):
        """
        Compute the sparse lift reward with optional reaching / grasp shaping.
        """
        reward = 0.0

        # Sparse completion reward.
        if self._check_success():
            reward = 2.25

        # Use a shaping reward.
        elif self.reward_shaping:

            # Reaching reward.
            dist = self._gripper_to_target(
                gripper=self.robots[0].gripper, target=self.hammer.root_body, target_type="body", return_distance=True
            )
            reaching_reward = 1 - np.tanh(10.0 * dist)
            reward += reaching_reward

            # Grasping reward.
            if self._check_grasp(gripper=self.robots[0].gripper, object_geoms=self.hammer):
                reward += 0.25

        # Scale reward if requested.
        if self.reward_scale is not None:
            reward *= self.reward_scale / 2.25

        return reward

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
        self.hammer = HammerObject(
            name="hammer",
            handle_radius=(0.015, 0.02),
            handle_length=(0.19, 0.21),
        )

        # Create placement initializer.
        if self.placement_initializer is not None:
            self.placement_initializer.reset()
            self.placement_initializer.add_objects(self.hammer)
        else:
            self.placement_initializer = UniformRandomSampler(
                name="hammer_sampler",
                mujoco_objects=self.hammer,
                x_range=[0.06, 0.08],
                y_range=[0.06, 0.08],
                z_offset=0.02,
                rotation=(-np.pi / 6, -np.pi / 6),
                rotation_axis='y',
                reference_pos=self.table_offset,
                ensure_object_boundary_in_range=False,
            )

        # Task includes arena, robot, and objects of interest.
        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.hammer],
        )

    def reset(self):
        """Sample the task yaw and a nearby wrist yaw for the new episode, then reset.

        Returns:
            The initial observation.
        """
        self._task_yaw_angle = self._sample_task_yaw_angle()
        self.robot_initial_yaw = self._task_yaw_angle + self.rng.uniform(-0.3 * np.pi, 0.3 * np.pi)
        return super().reset()

    def _setup_references(self):
        """
        Sets up references to important components. A reference is typically an
        index or a list of indices that point to the corresponding elements
        in a flatten array, which is how MuJoCo stores physical simulation data.
        """
        super()._setup_references()

        # Additional object references from this env.
        self.obj_body_id = dict(
            hammer=self.sim.model.body_name2id(self.hammer.root_body),
        )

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

                # Rotate the pos and quat according to the task.
                new_obj_pos, new_obj_quat = self.rotate_pos_quat(
                    pos=obj_pos,
                    quat=obj_quat,
                    rotation_point=[0.0, 0.0, 0.0],
                    yaw_angle=self._task_yaw_angle
                )
                self.sim.data.set_joint_qpos(obj.joints[0], np.concatenate([np.array(new_obj_pos), np.array(new_obj_quat)]))

        else:
            raise ValueError("Do not use deterministic resets")

        # Reset internal values.
        self._episode_ever_success = False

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

            # Sensor for hammer position.
            s, n = self._create_obj_pos_sensor("hammer")
            sensors.append(s)
            names.append(n)
            actives.append(True)

            # Sensor for hammer yaw.
            s, n = self._create_obj_yaw_sensor("hammer")
            sensors.append(s)
            names.append(n)
            actives.append(True)

            # Add sensor for the task yaw angle.
            s, n = self._create_task_yaw_sensor()
            sensors.append(s)
            names.append(n)
            actives.append(True)


            # Register all base sensors.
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
        Check whether the hammer has been lifted above the success height.
        """
        hammer_body_id = self.obj_body_id['hammer']
        hammer_height = self.sim.data.body_xpos[hammer_body_id][2]
        table_height = self.model.mujoco_arena.table_offset[2]

        # Hammer is higher than the table top by a success margin.
        return hammer_height > table_height + 0.15

    def visualize(self, vis_settings):
        """
        In addition to super call, visualize gripper site proportional to the distance to the hammer.

        Args:
            vis_settings (dict): Visualization keywords mapped to T/F, determining whether that specific
                component should be visualized. Should have "grippers" keyword as well as any other relevant
                options specified.
        """
        # Run superclass method first.
        super().visualize(vis_settings=vis_settings)

        # Color the gripper visualization site according to its distance to the hammer.
        if vis_settings["grippers"]:
            self._visualize_gripper_to_target(gripper=self.robots[0].gripper, target=self.hammer)
