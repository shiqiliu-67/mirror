"""Build the vectorized environments that the entry points run."""

import random

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor


def build_subproc_vec_env(env_spec, num_envs, env_kwargs, seed, render="auto"):
    """Build a vectorized environment.

    Args:
        env_spec: `EnvSpec` of the environment.
        num_envs: Number of worker processes (`SubprocVecEnv`). 0 builds a single
            environment in the current process (`DummyVecEnv`).
        env_kwargs: Keyword arguments for ``env_spec.make_env``; must contain
            ``observation_modes``.
        seed: Base seed. Environment ``i`` is seeded with ``seed * 100 + i``.
            Each worker process also seeds its global NumPy and Python RNGs
            with that value before building its environment.
        render: ``"auto"``, or True to record the frames for videos; see
            `EnvSpec`.

    Returns:
        The vectorized environment.
    """
    # Only the builder function is sent to the worker processes, which import
    # its module themselves.
    build_env = env_spec.make_env

    def make_env(rank, seed, seed_global_rngs=False):
        """Return a function that builds environment ``rank``.

        Args:
            rank: Index of the environment.
            seed: Base seed.
            seed_global_rngs: Whether to seed the global NumPy and Python RNGs
                before building the environment.
        """
        def _init():
            """Build and return the wrapped environment."""
            env_seed = seed * 100 + rank  # Space parallel env seeds apart by seed block.
            if seed_global_rngs:
                # Simulators such as robosuite draw initial states from the
                # global NumPy RNG. Worker processes do not inherit the seeded
                # state of the main process, so seed it here.
                np.random.seed(env_seed)
                random.seed(env_seed)
            env = build_env(env_kwargs=env_kwargs, seed=env_seed, render=render)
            return env
        return _init

    if num_envs > 0:
        env = SubprocVecEnv([make_env(i, seed, seed_global_rngs=True) for i in range(num_envs)])
        return env
    else:
        env = DummyVecEnv([make_env(i, seed) for i in range(1)])
        return env


def build_vec_env(env_spec, num_envs, seed, env_kwargs=None, render="auto"):
    """Build a vectorized environment with episode statistics and reset it once.

    Args:
        env_spec: `EnvSpec` of the environment.
        num_envs: Number of worker processes; 0 builds one environment in the
            current process.
        seed: Base seed; see `build_subproc_vec_env`.
        env_kwargs: Keyword arguments for ``env_spec.make_env``; must contain
            ``observation_modes``.
        render: See `build_subproc_vec_env`.

    Returns:
        The environment wrapped in `VecMonitor`, which also records ``success``
        in the episode statistics.
    """
    env = build_subproc_vec_env(
        env_spec,
        num_envs,
        seed=seed,
        env_kwargs=env_kwargs,
        render=render
    )
    env = VecMonitor(env, filename=None, info_keywords=("success",))

    print("Environment observation space:", env.observation_space)
    print("Environment action space:", env.action_space)

    # Reset to initialize.
    env.reset()

    return env
