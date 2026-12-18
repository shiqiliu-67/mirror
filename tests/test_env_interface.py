"""MIRROR reaches environments only through `mirror.envs.EnvSpec`.

The method package imports no simulator and no module of ``envs/``. A small
environment written against the conventions of `EnvSpec` runs through the
environment loader, the behavior policy loader and the data collector.
"""

import ast
import json
from pathlib import Path

import gymnasium as gym
import h5py
import numpy as np
import pytest
import torch

from mirror.data.collector import DataCollector
from mirror.envs import EnvSpec, FrameSkip, build_behavior_policy, build_vec_env, load_env_spec

REPO_ROOT = Path(__file__).resolve().parents[1]
MIRROR_DIR = REPO_ROOT / "mirror"
ENVIRONMENT_PACKAGES = ("envs", "robosuite", "mujoco", "mimicgen")


# ----------------------------- A toy environment ----------------------------


class ToyEnv(gym.Env):
    """A point on a plane that the actions move; solved near the origin."""

    def __init__(self, observation_modes, seed, terminate_when_success=False, horizon=6):
        self.observation_space = gym.spaces.Dict(
            {mode: gym.spaces.Box(-10.0, 10.0, (2,), np.float32) for mode in observation_modes}
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.terminate_when_success = terminate_when_success
        self.horizon = horizon
        self.rng = np.random.default_rng(seed)
        self.task_names, self.task_weights = ["all"], [1.0]

    def _obs(self):
        return {mode: self.position.astype(np.float32) for mode in self.observation_space.spaces}

    def reset(self, seed=None, options=None):
        self.position = self.rng.uniform(-1.0, 1.0, 2)
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        self.position = self.position + 0.5 * np.asarray(action, dtype=float)
        self.t += 1
        distance = float(np.linalg.norm(self.position))
        success = distance < 0.2
        reward_values = np.array([-distance, float(success)], np.float32)
        terminated = success and self.terminate_when_success
        truncated = self.t >= self.horizon
        info = {"reward_values": reward_values, "success": success}
        return self._obs(), float(reward_values.sum()), terminated, truncated, info

    def render(self):
        return np.zeros((8, 8, 3), np.uint8)

    def get_task_names(self):
        return self.task_names

    def set_task_names(self, names):
        self.task_names = list(names)

    def get_task_weights(self):
        return self.task_weights

    def set_task_weights(self, weights):
        self.task_weights = list(weights)


def make_toy_env(env_kwargs, seed, render="auto"):
    env = ToyEnv(seed=seed, **env_kwargs)
    return FrameSkip(env, skip=2, render=render is True)


class ToyPolicy:
    """Scripted policy: step toward the origin."""

    def __init__(self, num_envs):
        self.num_envs = num_envs

    def get_action(self, obs):
        return np.clip(-obs["state"], -1.0, 1.0)


TOY = EnvSpec(
    name="toy",
    make_env=make_toy_env,
    action_labels=("x", "y"),
    visualize_obs=lambda obs: {},
    make_behavior_policy=ToyPolicy,
    ground_truth_observation_modes=("goal",),
)


# ----------------------------- Separation -----------------------------------


def imported_top_level_names(path):
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


@pytest.mark.parametrize("path", sorted(MIRROR_DIR.rglob("*.py")), ids=lambda path: path.relative_to(REPO_ROOT).as_posix())
def test_mirror_imports_no_environment_code(path):
    assert not imported_top_level_names(path) & set(ENVIRONMENT_PACKAGES)


# Imports every module of the mirror package and prints the environment
# packages that are loaded afterwards.
IMPORT_MIRROR = r"""
import importlib, json, pkgutil, sys
import mirror
names = [info.name for info in pkgutil.walk_packages(mirror.__path__, "mirror.")]
for name in names:
    importlib.import_module(name)
loaded = sorted({module.split(".")[0] for module in sys.modules} & set(sys.argv[1:]))
print("RESULT=" + json.dumps({"modules": len(names), "loaded": loaded}))
"""


def test_importing_mirror_loads_no_environment_code(run_python):
    process = run_python(IMPORT_MIRROR, *ENVIRONMENT_PACKAGES)
    lines = [line for line in process.stdout.splitlines() if line.startswith("RESULT=")]
    assert lines, process.stderr[-4000:]
    report = json.loads(lines[-1][len("RESULT="):])
    assert report["modules"] > 20
    assert report["loaded"] == []


# ----------------------------- The robosuite tasks --------------------------


@pytest.mark.parametrize(
    "entry_point, name, action_dim",
    [
        ("envs.robosuite:DRAWER_OPEN", "robosuite_drawer_open", 4),
        ("envs.robosuite:DRAWER_CLOSE", "robosuite_drawer_close", 4),
        ("envs.robosuite:CUBE_DROP", "robosuite_cube_drop", 4),
        ("envs.robosuite:HAMMER_LIFT", "robosuite_hammer_lift", 5),
    ],
)
def test_robosuite_specs(entry_point, name, action_dim):
    env_spec = load_env_spec(entry_point)
    assert env_spec.name == name
    assert len(env_spec.action_labels) == action_dim
    assert env_spec.ground_truth_observation_modes == ("task_yaw_angle",)
    assert env_spec.make_behavior_policy is not None


# ----------------------------- load_env_spec --------------------------------


@pytest.mark.parametrize("entry_point", ["envs.robosuite", "envs.robosuite:", ":CUBE_DROP"])
def test_env_spec_needs_module_and_attribute(entry_point):
    with pytest.raises(ValueError, match="package.module:ATTRIBUTE"):
        load_env_spec(entry_point)


def test_env_spec_must_be_an_env_spec():
    with pytest.raises(TypeError, match="not an EnvSpec"):
        load_env_spec("envs.robosuite:TASK_YAW_ANGLE_MODE")


def test_env_spec_is_found_by_its_module_path():
    assert load_env_spec(f"{__name__}:TOY") is TOY


# ----------------------------- A run on the toy environment -----------------


def test_load_env_builds_and_seeds_the_environment():
    env = build_vec_env(TOY, num_envs=0, seed=3, env_kwargs={"observation_modes": ["state"]})
    assert env.num_envs == 1
    assert env.action_space.shape == (2,)
    assert list(env.observation_space.spaces) == ["state"]
    first = env.reset()["state"]
    # Environment i of seed s is seeded with s * 100 + i.
    expected = np.random.default_rng(300).uniform(-1.0, 1.0, (2, 2))[1].astype(np.float32)
    assert np.array_equal(first[0], expected)
    env.close()


def test_render_mode_returns_the_skipped_frames():
    env = build_vec_env(TOY, num_envs=0, seed=3, env_kwargs={"observation_modes": ["state"]}, render=True)
    _, _, _, infos = env.step(np.zeros((1, 2), np.float32))
    assert len(infos[0]["skipped_obs"]) == len(infos[0]["rendered_images"]) == 2
    env.close()


def test_behavior_policy_comes_from_the_spec():
    config = {"basic": {"env_spec": f"{__name__}:TOY"}, "behavior_policy": {"algorithm": "script"}}
    policy = build_behavior_policy(4, config)
    assert isinstance(policy, ToyPolicy) and policy.num_envs == 4


def test_action_plots_use_the_spec_labels():
    image = TOY.visualize_action(np.array([0.5, -0.5], np.float32))
    assert image.ndim == 3 and image.shape[-1] == 3


def test_data_collector_records_the_toy_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    modes = ["state", *TOY.ground_truth_observation_modes]
    env = build_vec_env(TOY, num_envs=0, seed=1, env_kwargs={"observation_modes": modes})
    collector = DataCollector(exp_name="toy", observation_modes=modes, env=env, device=torch.device("cpu"), seed=1)
    path = collector.collect(num_steps=20, policy=ToyPolicy(1), prefix="train")
    collector.process(path)
    env.close()

    assert Path(path) == Path("data/datasets/toy/seed_1/train.hdf5")
    with h5py.File(path, "r") as f:
        assert sorted(f["data"]) == ["action", "done", "obs_raw@goal", "obs_raw@state", "reward", "reward_values"]
        assert f["data/reward_values"].shape == (20, 1, 2)
        assert f["processed/curr_index"].shape[0] > 0
        assert "stats/obs_raw@state@mean" in f
