"""The MIT-licensed code never loads the NVIDIA-licensed drawer modules.

The Drawer Opening and Drawer Closing tasks are derived from MimicGen and stay
under the NVIDIA Source Code License (non-commercial use only). The Cube
Dropping and Hammer Lifting tasks and the method code must run without them
(see THIRD_PARTY_NOTICES.md). Each check imports in a fresh interpreter, so
modules loaded by one check never leak into another.
"""

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

NVIDIA_MODULES = (
    "envs.robosuite.objects.drawer",
    "envs.robosuite.tasks.drawer_close",
    "envs.robosuite.tasks.drawer_open",
)
NVIDIA_NOTICE = "Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES"

# The environment interface, the task specs, the two MIT-licensed tasks and
# every Python entry point.
ENTRY_POINTS = sorted(
    f"mirror.{path.stem}" for path in (REPO_ROOT / "mirror").glob("*.py") if path.stem != "__init__"
)
ISOLATED_MODULES = [
    "mirror.envs",
    "envs.robosuite",
    "envs.robosuite.tasks.cube_drop",
    "envs.robosuite.tasks.hammer_lift",
    *ENTRY_POINTS,
]
DRAWER_TASK = "envs.robosuite.tasks.drawer_open"

RESULT = "RESULT="

# Imports one module and prints which of the given NVIDIA modules it loaded.
IMPORT_MODULE = r"""
import importlib, json, sys
importlib.import_module(sys.argv[1])
print("RESULT=" + json.dumps(sorted(set(sys.argv[2:]) & set(sys.modules))))
"""

# Builds each task through its EnvSpec with a stub in place of robosuite (the
# task classes are imported inside envs.robosuite.env_factory.make_env) and
# prints which NVIDIA modules were loaded after each task, and which classes
# were built.
BUILD_TASKS = r"""
import json, sys
import gymnasium as gym
import numpy as np
import envs.robosuite as specs
import envs.robosuite.env_factory as env_factory
from mirror.envs.vec_env import build_subproc_vec_env


class StubEnv(gym.Env):
    observation_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)

    def reset(self, seed=None, options=None):
        return np.zeros(1, np.float32), {}

    def step(self, action):
        return np.zeros(1, np.float32), 0.0, False, False, {}


built = []


def build_stub(env_class, **kwargs):
    built.append(f"{env_class.__module__}.{env_class.__name__}")
    return StubEnv()


env_factory._load_robosuite_env = build_stub
report = {}
for spec in (specs.CUBE_DROP, specs.HAMMER_LIFT, specs.DRAWER_CLOSE):
    build_subproc_vec_env(spec, num_envs=0, env_kwargs={"observation_modes": []}, seed=1)
    report[spec.name] = sorted(set(sys.argv[1:]) & set(sys.modules))
report["built"] = built
print("RESULT=" + json.dumps(report))
"""


def result_of(process):
    """The JSON that a child process printed after RESULT=."""
    for line in reversed(process.stdout.splitlines()):
        if line.startswith(RESULT):
            return json.loads(line[len(RESULT):])
    raise AssertionError(f"the child process failed (exit code {process.returncode}):\n{process.stderr[-4000:]}")


@pytest.fixture(scope="module")
def children(run_python_jobs):
    jobs = {name: (IMPORT_MODULE, (name, *NVIDIA_MODULES)) for name in [*ISOLATED_MODULES, DRAWER_TASK]}
    jobs["build tasks"] = (BUILD_TASKS, NVIDIA_MODULES)
    return run_python_jobs(jobs)


def test_nvidia_modules_are_the_files_with_the_nvidia_notice():
    files = list(REPO_ROOT.glob("*.py"))
    for package in REPO_ROOT.iterdir():
        if (package / "__init__.py").is_file():
            files += package.rglob("*.py")
    marked = sorted(
        ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
        for path in files
        if NVIDIA_NOTICE in path.read_text(encoding="utf-8")
    )
    assert marked == sorted(NVIDIA_MODULES)


@pytest.mark.parametrize("module", ISOLATED_MODULES)
def test_module_loads_no_nvidia_code(module, children):
    assert result_of(children[module]) == []


def test_drawer_task_loads_the_nvidia_modules(children):
    # Control for the test above: the check sees the NVIDIA modules when they are loaded.
    assert result_of(children[DRAWER_TASK]) == sorted(NVIDIA_MODULES)


def test_building_cube_drop_and_hammer_lift_loads_no_nvidia_code(children):
    report = result_of(children["build tasks"])
    assert report["built"] == [
        "envs.robosuite.tasks.cube_drop.CubeDrop",
        "envs.robosuite.tasks.hammer_lift.HammerLift",
        "envs.robosuite.tasks.drawer_close.DrawerClose",
    ]
    assert report["robosuite_cube_drop"] == []
    assert report["robosuite_hammer_lift"] == []
    # Control: building a drawer task does load them.
    assert set(report["robosuite_drawer_close"]) == {
        "envs.robosuite.objects.drawer",
        "envs.robosuite.tasks.drawer_close",
    }
