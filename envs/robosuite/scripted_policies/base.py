"""Base classes for the scripted stage-machine policies that generate the demonstrations."""

import numpy as np


class VectorizedPolicy:
    """Run one single-environment scripted policy per sub-environment of a vectorized env."""

    def __init__(self, num_envs, single_policy_cls):
        """Create one policy per environment.

        Args:
            num_envs: Number of vectorized environments.
            single_policy_cls: `StagePolicy` subclass, instantiated without arguments.
        """
        self.single_policies = [single_policy_cls() for _ in range(num_envs)]

    def get_action(self, obs):
        """Return the batched action for a batched observation.

        Args:
            obs: Dict of arrays whose first dimension indexes the environments.

        Returns:
            np.ndarray: One action per environment, stacked along the first dimension.
        """
        actions = []
        for i, policy in enumerate(self.single_policies):
            obs_i = {key: value[i] for key, value in obs.items()}
            actions.append(policy.get_action(obs_i))
        return np.stack(actions, axis=0)


class StagePolicy:
    """Scripted policy that steps through a fixed sequence of stages.

    Each stage gives a target end-effector position, an optional target yaw and
    a gripper command (`get_stage_command`). The policy moves toward the target
    with a proportional controller and advances to the next stage once the
    target has been held within tolerance or the stage times out. Subclasses
    implement `decompose_state` and `get_stage_command`, and may override
    `should_reset` and `after_reset`.
    """

    def __init__(
        self,
        *,
        stages,
        action_dim,
        k_pos,
        k_yaw=0.0,
        action_std=None,
        yaw_action_idx=None,
        gripper_action_idx=None,
        position_scale="tanh",
    ):
        """Configure the stages and the controller.

        Args:
            stages: Ordered dict mapping each stage name to its settings:
                ``tol_pos`` (m), ``tol_yaw`` (rad), ``success_required``
                (consecutive steps within tolerance) and ``timeout`` (steps).
            action_dim: Size of the action vector.
            k_pos: Proportional gain on the position error (scalar or per axis).
            k_yaw: Proportional gain on the yaw error.
            action_std: Standard deviation of the Gaussian noise added to each
                action dimension; None means no noise.
            yaw_action_idx: Index of the yaw action, or None if yaw is not controlled.
            gripper_action_idx: Index of the gripper action, or None.
            position_scale: How the norm of the position action is limited to
                at most 1: ``"tanh"`` or ``"clip"``.
        """
        self.stages = stages
        self.stage_names = list(stages)
        self.stage_name = self.stage_names[0]

        self.action_dim = action_dim
        self.k_pos = np.asarray(k_pos, dtype=float)
        self.k_yaw = float(k_yaw)
        self.yaw_action_idx = yaw_action_idx
        self.gripper_action_idx = gripper_action_idx
        self.position_scale = position_scale

        self.eef_pos = None
        self.eef_yaw = None
        self.num_stage_success = 0
        self.stage_timer = 0

        if action_std is None:
            action_std = np.zeros(action_dim, dtype=float)
        self.action_std = np.asarray(action_std, dtype=float)
        if self.action_std.shape != (action_dim,):
            raise ValueError(f"Expected action_std shape {(action_dim,)}, got {self.action_std.shape}")

    @property
    def stage_config(self):
        """Settings dict of the current stage."""
        return self.stages[self.stage_name]

    @staticmethod
    def as_array(value):
        """Return ``value`` as a NumPy array."""
        return np.asarray(value)

    @staticmethod
    def as_scalar(value):
        """Return a single-element array-like as a Python float."""
        return float(np.asarray(value).item())

    def remember_initial(self, attr_name, value):
        """Store ``value`` in attribute ``attr_name`` unless that attribute is already set.

        Arrays are copied. Used to keep object poses from the first step of an episode.
        """
        if getattr(self, attr_name) is None:
            if isinstance(value, np.ndarray):
                value = value.copy()
            setattr(self, attr_name, value)

    def reset(self):
        """Return to the first stage, clear the counters and call `after_reset`."""
        self.stage_name = self.stage_names[0]
        self.num_stage_success = 0
        self.stage_timer = 0
        self.after_reset()

    def after_reset(self):
        """Hook for subclasses to clear their per-episode state."""
        pass

    def _wrap_angle(self, angle):
        """Wrap an angle to [-pi, pi)."""
        return (angle + np.pi) % (2 * np.pi) - np.pi

    def choose_closest_yaw(self, *candidates):
        """Return the candidate yaw closest to the current end-effector yaw."""
        return min(candidates, key=lambda yaw: abs(self._wrap_angle(yaw - self.eef_yaw)))

    def move_to_target(self, target_pos, target_yaw=None):
        """Compute a proportional action toward a target pose.

        Args:
            target_pos: Target end-effector position.
            target_yaw: Target end-effector yaw, or None to leave the yaw action at zero.

        Returns:
            np.ndarray: Action of size ``action_dim``, clipped to [-1, 1]. The
            gripper entry is zero.
        """
        pos_error = target_pos - self.eef_pos
        pos_action = self.k_pos * pos_error
        pos_norm = np.linalg.norm(pos_action)

        if pos_norm > 1e-8:
            if self.position_scale == "tanh":
                speed = np.tanh(pos_norm)
            elif self.position_scale == "clip":
                speed = min(pos_norm, 1.0)
            else:
                raise ValueError(f"Unknown position_scale: {self.position_scale}")
            pos_action = pos_action / pos_norm * speed
        else:
            pos_action = np.zeros_like(pos_action)

        action = np.zeros(self.action_dim, dtype=float)
        action[:3] = pos_action

        if self.yaw_action_idx is not None and target_yaw is not None:
            yaw_error = self._wrap_angle(target_yaw - self.eef_yaw)
            action[self.yaw_action_idx] = self.k_yaw * yaw_error

        return np.clip(action, -1, 1)

    def finalize_action(self, action, gripper=None):
        """Add Gaussian action noise, set the gripper command and clip to [-1, 1].

        The noise is drawn from NumPy's global random generator.

        Args:
            action: Action from `move_to_target`.
            gripper: Gripper command, or None to leave that entry unchanged.

        Returns:
            np.ndarray: Final action.
        """
        action = action + np.random.normal(0.0, self.action_std, size=action.shape)
        if self.gripper_action_idx is not None and gripper is not None:
            action[self.gripper_action_idx] = gripper
        return np.clip(action, -1, 1)

    def check_success(self, target_pos, target_yaw):
        """Update the in-tolerance counter of the current stage.

        Args:
            target_pos: Target end-effector position.
            target_yaw: Target yaw, or None to ignore the yaw error.

        Returns:
            bool: True once the end effector has stayed within the stage
            tolerances for ``success_required`` consecutive steps.
        """
        pos_error = np.linalg.norm(target_pos - self.eef_pos)
        yaw_error = 0.0 if target_yaw is None else abs(self._wrap_angle(target_yaw - self.eef_yaw))

        if pos_error < self.stage_config["tol_pos"] and yaw_error < self.stage_config["tol_yaw"]:
            self.num_stage_success += 1
        else:
            self.num_stage_success = 0

        return self.num_stage_success >= self.stage_config["success_required"]

    def check_timeout(self):
        """Return True when the current stage has run for ``timeout`` steps."""
        return self.stage_timer >= self.stage_config["timeout"]

    def move_to_next_stage(self):
        """Advance to the next stage and clear the counters; nothing happens in the last stage."""
        stage_idx = self.stage_names.index(self.stage_name)
        if stage_idx + 1 < len(self.stage_names):
            self.stage_name = self.stage_names[stage_idx + 1]
            self.num_stage_success = 0
            self.stage_timer = 0

    def should_reset(self):
        """Return True if the policy should restart from the first stage.

        The scripted policies are not told about episode boundaries, so
        subclasses detect a new episode (or a failed attempt) from the
        observation. The base class never restarts.
        """
        return False

    def get_stage_command(self):
        """Return ``(target_pos, target_yaw, gripper)`` for the current stage."""
        raise NotImplementedError

    def get_action(self, obs, verbose=False):
        """Return the action for one environment and advance the stage machine.

        Args:
            obs: Observation dict of a single environment.
            verbose: Unused.

        Returns:
            np.ndarray: Action of size ``action_dim``.
        """
        del verbose

        self.decompose_state(obs)
        self.stage_timer += 1

        target_pos, target_yaw, gripper = self.get_stage_command()
        action = self.move_to_target(target_pos, target_yaw)
        action = self.finalize_action(action, gripper)

        if self.should_reset():
            self.reset()

        if self.check_success(target_pos, target_yaw) or self.check_timeout():
            self.move_to_next_stage()

        return action
