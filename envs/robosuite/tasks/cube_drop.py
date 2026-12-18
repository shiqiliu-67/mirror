# Copyright (c) 2025-2026 The MIRROR authors. MIT License.
# Portions adapted from robosuite v1.5.1 environment templates
# (robosuite/environments/manipulation/stack.py),
# Copyright (c) 2022 Stanford Vision and Learning Lab and UT Robot Perception and
# Learning Lab. MIT License (licenses/LICENSE-robosuite.txt).

"""Cube Dropping task: pick up a cube and drop it into a pot."""

import numpy as np

from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import CustomMaterial
from robosuite.utils.observables import Observable
from robosuite.utils.placement_samplers import SequentialCompositeSampler, UniformRandomSampler

from envs.robosuite.objects.pot import PotObject
from envs.robosuite.tasks.base import BaseEnv


class CubeDrop(BaseEnv):
    """
    Pick-and-place task where the robot drops a cube into a pot.

    This environment adds task-conditioned yaw randomization, object
    placement, and task-specific observables on top of `BaseEnv`.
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
            dict: ``r_reach``, ``r_grasp``, ``r_lift``, ``r_align``, ``r_stack``
            and ``r_action`` (negative action norm).
        """
        # Reaching is successful when the gripper site is close to the center of the cube.
        cube_pos = self.sim.data.body_xpos[self.obj_body_id['cube']]
        pot_pos = self.sim.data.body_xpos[self.obj_body_id['pot']]
        gripper_pos = self._gripper_pos(self.robots[0].gripper)
        dist = min([np.linalg.norm(x - cube_pos) for x in gripper_pos])
        r_reach = (1 - np.tanh(10.0 * dist))

        # Grasping reward.
        grasping_cube = self._check_grasp(gripper=self.robots[0].gripper, object_geoms=self.cube)
        r_grasp = 1.0 if grasping_cube else 0.0

        # Lifting succeeds when the cube is above the table top by a margin.
        cube_height = cube_pos[2]
        table_height = self.table_offset[2]
        lift_height = cube_height - table_height
        r_lift = (1 - np.tanh(10.0 * lift_height))

        # Aligning is successful when cube is right above pot.
        dist = np.linalg.norm(np.array(cube_pos[:2]) - np.array(pot_pos[:2]))
        r_align = (1 - np.tanh(10.0 * dist))

        # Stacking succeeds when the block is in the pot.
        r_stack = 0.0
        cube_lifted = lift_height > 0.02
        cube_touching_pot = self.check_contact(self.cube, self.pot)
        if not grasping_cube and cube_lifted and cube_touching_pot:
            r_stack = 1.0

        # Action penalty.
        r_action = - np.linalg.norm(action)

        return {
            'r_reach': r_reach,
            'r_grasp': r_grasp,
            'r_lift': r_lift,
            'r_align': r_align,
            'r_stack': r_stack,
            'r_action': r_action,
        }

    def reward(self, action):
        """
        Compute the task reward from staged reaching, lifting, and drop terms.
        """
        r_reach, r_lift, r_stack = self.staged_rewards()

        if self.reward_shaping:
            reward = max(r_reach, r_lift, r_stack)
        else:
            reward = 2.0 if r_stack > 0 else 0.0

        if self.reward_scale is not None:
            reward *= self.reward_scale / 2.0

        return reward

    def staged_rewards(self):
        """
        Helper function to calculate staged rewards based on current physical states.

        Returns:
            3-tuple:

                - (float): reward for reaching and grasping
                - (float): reward for lifting and aligning
                - (float): reward for stacking
        """
        # Reaching is successful when the gripper site is close to the center of the cube.
        cube_pos = self.sim.data.body_xpos[self.obj_body_id['cube']]
        pot_pos = self.sim.data.body_xpos[self.obj_body_id['pot']]
        dist = min(
            [
                np.linalg.norm(self.sim.data.site_xpos[self.robots[0].eef_site_id[arm]] - cube_pos)
                for arm in self.robots[0].arms
            ]
        )
        r_reach = (1 - np.tanh(10.0 * dist)) * 0.25

        # Grasping reward.
        grasping_cube = self._check_grasp(gripper=self.robots[0].gripper, object_geoms=self.cube)
        if grasping_cube:
            r_reach += 0.25

        # Lifting succeeds when the cube is above the table top by a margin.
        cube_height = cube_pos[2]
        table_height = self.table_offset[2]
        cube_lifted = cube_height > table_height + 0.02
        r_lift = 1.0 if cube_lifted else 0.0

        # Aligning is successful when cube is right above pot.
        if cube_lifted:
            horiz_dist = np.linalg.norm(np.array(cube_pos[:2]) - np.array(pot_pos[:2]))
            r_lift += 0.5 * (1 - np.tanh(horiz_dist))

        # Stacking succeeds when the block is lifted and the gripper is not holding the object.
        r_stack = 0
        cube_touching_pot = self.check_contact(self.cube, self.pot)
        if not grasping_cube and r_lift > 0 and cube_touching_pot:
            r_stack = 2.0

        return r_reach, r_lift, r_stack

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
        tex_attrib = {
            "type": "cube",
        }
        mat_attrib = {
            "texrepeat": "1 1",
            "specular": "0.4",
            "shininess": "0.1",
        }
        redwood = CustomMaterial(
            texture="WoodRed",
            tex_name="redwood",
            mat_name="redwood_mat",
            tex_attrib=tex_attrib,
            mat_attrib=mat_attrib,
        )
        self.cube = BoxObject(
            name="cube",
            size_min=[0.02, 0.02, 0.02],
            size_max=[0.02, 0.02, 0.02],
            rgba=[1, 0, 0, 1],
            material=redwood,
        )
        self.pot = PotObject(
            name="pot"
        )

        # Create placement initializer.
        if self.placement_initializer is not None:
            self.placement_initializer.reset()
        else:
            self.placement_initializer = SequentialCompositeSampler(name="ObjectSampler")

            # Add Pot sampler.
            self.placement_initializer.append_sampler(
                sampler=UniformRandomSampler(
                    name="pot_sampler",
                    mujoco_objects=self.pot,
                    x_range=[-0.08, -0.04],
                    y_range=[-0.08, -0.04],
                    z_offset=-0.1,
                    rotation=(-0.05, 0.05),
                    rotation_axis='z',
                    ensure_object_boundary_in_range=False,
                    ensure_valid_placement=True,
                    reference_pos=self.table_offset,
                )
            )

            # Add Cube sampler.
            self.placement_initializer.append_sampler(
                sampler=UniformRandomSampler(
                    name="cube_sampler",
                    mujoco_objects=self.cube,
                    x_range=[0.06, 0.10],
                    y_range=[0.06, 0.10],
                    z_offset=0.02,
                    rotation=(-0.05, 0.05),
                    rotation_axis='z',
                    reference_pos=self.table_offset,
                )
            )

        # Task includes arena, robot, and objects of interest.
        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.cube, self.pot],
        )

    def reset(self):
        """Sample the task yaw for the new episode, then reset.

        Returns:
            The initial observation.
        """
        self._task_yaw_angle = self._sample_task_yaw_angle()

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
            cube=self.sim.model.body_name2id(self.cube.root_body),
            pot=self.sim.model.body_name2id(self.pot.root_body),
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
                self.sim.data.set_joint_qpos(obj.joints[0], np.concatenate([np.array(new_obj_pos), np.array(obj_quat)]))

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

            # Sensor for cube position.
            s, n = self._create_obj_pos_sensor("cube")
            sensors.append(s)
            names.append(n)
            actives.append(True)

            # Sensor for cube yaw.
            s, n = self._create_obj_yaw_sensor("cube")
            sensors.append(s)
            names.append(n)
            actives.append(True)

            # Sensor for pot position.
            s, n = self._create_obj_pos_sensor("pot")
            sensors.append(s)
            names.append(n)
            actives.append(True)

            # Sensor for pot yaw.
            s, n = self._create_obj_yaw_sensor("pot")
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
        Check whether the cube has been released into the pot.
        """
        _, _, r_stack = self.staged_rewards()
        return r_stack > 0

    def visualize(self, vis_settings):
        """
        In addition to super call, visualize gripper site proportional to the distance to the cube.

        Args:
            vis_settings (dict): Visualization keywords mapped to T/F, determining whether that specific
                component should be visualized. Should have "grippers" keyword as well as any other relevant
                options specified.
        """
        # Run superclass method first.
        super().visualize(vis_settings=vis_settings)

        # Color the gripper visualization site according to its distance to the cube.
        if vis_settings["grippers"]:
            self._visualize_gripper_to_target(gripper=self.robots[0].gripper, target=self.cube)
