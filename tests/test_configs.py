"""Checks of the YAML configs: inheritance, model paths, loss weights and groups.

The symmetry-discovery configs follow the paper's naming map: MIRROR, the
SymGAN and LaLiGAN baselines (the MIRROR model and group trained with a subset
of the loss terms) and the four loss ablations of MIRROR.
"""

import copy
import functools
import inspect
import math
import os
from pathlib import Path

import pytest
import yaml

from mirror.utils.config import load_yaml_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"

# Task IDs, in the order of the paper.
TASKS = ("robosuite_drawer_open", "robosuite_drawer_close", "robosuite_cube_drop", "robosuite_hammer_lift")

# Loss weights of each symmetry-discovery method, by config suffix. w_adv
# weights L_adv; w_id, w_comp and w_inv weight L_id, L_comp and L_inv.
MIRROR_WEIGHTS = {"w_adv": 1.0, "w_id": 1.0, "w_comp": 1.0, "w_inv": 1.0}
METHOD_WEIGHTS = {
    "mirror": MIRROR_WEIGHTS,
    "symgan": {"w_adv": 1.0, "w_id": 0.0, "w_comp": 0.0, "w_inv": 0.0},
    "laligan": {"w_adv": 1.0, "w_id": 1.0, "w_comp": 0.0, "w_inv": 0.0},
    # Each ablation turns off exactly one loss term of MIRROR.
    "mirror_wo_adv": {**MIRROR_WEIGHTS, "w_adv": 0.0},
    "mirror_wo_id": {**MIRROR_WEIGHTS, "w_id": 0.0},
    "mirror_wo_comp": {**MIRROR_WEIGHTS, "w_comp": 0.0},
    "mirror_wo_inv": {**MIRROR_WEIGHTS, "w_inv": 0.0},
}
LOSS_WEIGHTS = tuple(MIRROR_WEIGHTS)
NAMING_MAP = [(task, method) for task in TASKS for method in METHOD_WEIGHTS]

ALL_CONFIGS = sorted(path.relative_to(REPO_ROOT).as_posix() for path in CONFIG_DIR.rglob("*.y*ml"))
SYMMETRY_STEMS = sorted(path.stem for path in (CONFIG_DIR / "symmetry").glob("*.yaml"))


@functools.lru_cache(maxsize=None)
def _load(rel_path):
    # load_yaml_config resolves "inherit" paths against the working directory.
    cwd = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        return load_yaml_config(rel_path)
    finally:
        os.chdir(cwd)


def resolved(rel_path):
    """The config after inheritance (a copy that the test may change)."""
    return copy.deepcopy(_load(rel_path))


def raw(rel_path):
    """The config file as written, without inheritance."""
    with open(REPO_ROOT / rel_path) as f:
        return yaml.safe_load(f)


def symmetry_config(stem):
    return f"configs/symmetry/{stem}.yaml"


def task_of(stem):
    """The task ID that a config file name starts with, or None."""
    return next((task for task in TASKS if stem == task or stem.startswith(task + "_")), None)


@pytest.mark.parametrize("rel_path", ALL_CONFIGS)
def test_config_resolves(rel_path):
    config = resolved(rel_path)
    assert isinstance(config, dict) and config, f"{rel_path} is empty"
    assert "inherit" not in config
    parent = raw(rel_path).get("inherit")
    if parent is not None:
        assert parent.startswith("configs/"), f"{rel_path} inherits {parent}, which is outside configs/"


@pytest.mark.parametrize("rel_path", [path for path in ALL_CONFIGS if path != "configs/basic/base.yaml"])
def test_config_belongs_to_the_task_in_its_name(rel_path):
    task = task_of(Path(rel_path).stem)
    assert task is not None, f"{rel_path} does not start with a task ID ({', '.join(TASKS)})"
    assert resolved(rel_path)["basic"]["env_spec"] == f"envs.robosuite:{task.removeprefix('robosuite_').upper()}"


@pytest.mark.parametrize("task, method", NAMING_MAP)
def test_naming_map_config_exists(task, method):
    path = CONFIG_DIR / "symmetry" / f"{task}_{method}.yaml"
    assert path.is_file(), f"missing {path.relative_to(REPO_ROOT)}"


def test_no_symmetry_config_outside_the_naming_map():
    # The scripts select configs by name, and mirror.train_policy prefers
    # configs/symmetry/<exp>.yaml over configs/data_collection/<exp>.yaml.
    expected = {f"{task}_{method}" for task, method in NAMING_MAP}
    unexpected = sorted(set(SYMMETRY_STEMS) - expected)
    assert not unexpected, f"configs/symmetry/ holds configs outside the naming map: {unexpected}"


@pytest.mark.parametrize("task", TASKS)
def test_data_collection_config(task):
    """bc, exsym and every symmetry config of a task share its data-collection config."""
    stem = f"{task}_all"
    rel_path = f"configs/data_collection/{stem}.yaml"
    assert (REPO_ROOT / rel_path).is_file(), f"missing {rel_path}"
    config = resolved(rel_path)
    paths = [
        config["train_dataset"]["path"],
        config["eval_dataset"]["path"],
        *config["basic"]["obs_feature_model"].values(),
    ]
    for path in paths:
        assert stem in Path(path).parts, f"{rel_path}: {path} is not in a {stem} folder"
    assert (REPO_ROOT / config["behavior_policy_config"]).is_file()


@pytest.mark.parametrize("stem", SYMMETRY_STEMS)
def test_symmetry_model_path_names_its_config(stem):
    # mirror.eval_symmetry writes the symmetry scores to the same path, with data/
    # replaced by evaluation_results/.
    model_path = resolved(symmetry_config(stem))["basic"]["symmetry_model"]
    assert model_path == f"data/symmetry_models/{stem}/RANDOM_SEED/CHECKPOINT_STEP"


@pytest.mark.parametrize("stem", SYMMETRY_STEMS)
def test_symmetry_config_inherits_its_task_data_config(stem):
    assert raw(symmetry_config(stem))["inherit"] == f"configs/data_collection/{task_of(stem)}_all.yaml"


@pytest.mark.parametrize("task, method", NAMING_MAP)
def test_loss_weights(task, method):
    section = resolved(symmetry_config(f"{task}_{method}"))["symmetry_train"]
    assert {name: section.get(name) for name in LOSS_WEIGHTS} == METHOD_WEIGHTS[method]


@pytest.mark.parametrize("task", TASKS)
def test_methods_differ_only_in_loss_weights(task):
    """SymGAN, LaLiGAN and the ablations use MIRROR's model, group and hyperparameters."""

    def shared_settings(method):
        config = resolved(symmetry_config(f"{task}_{method}"))
        del config["basic"]["symmetry_model"]
        for name in LOSS_WEIGHTS:
            del config["symmetry_train"][name]
        return config

    mirror = shared_settings("mirror")
    for method in METHOD_WEIGHTS:
        assert shared_settings(method) == mirror, f"{task}_{method} differs from {task}_mirror in more than the loss weights"


@pytest.fixture(scope="module")
def trainer_arguments():
    from mirror.symmetry.symmetry_trainer import SymmetryTrainer

    return set(inspect.signature(SymmetryTrainer.__init__).parameters) - {"self"}


@pytest.mark.parametrize("stem", SYMMETRY_STEMS)
def test_symmetry_settings_are_trainer_arguments(stem, trainer_arguments):
    # mirror.train_symmetry passes this section to the trainer as keyword arguments.
    section = resolved(symmetry_config(stem))["symmetry_train"]
    unknown = sorted(set(section) - trainer_arguments)
    assert not unknown, f"SymmetryTrainer does not accept {unknown}"


@pytest.mark.parametrize("stem", SYMMETRY_STEMS)
def test_symmetry_groups(stem):
    """Training samples SO(2) angles from N(0, pi^2); evaluation enumerates a cyclic group."""
    from mirror.networks.group_generator import CyclicGroup, SO2Group
    from mirror.networks.factory import load_generator

    config = resolved(symmetry_config(stem))
    train_group = load_generator(config["group_train"])
    assert type(train_group) is SO2Group
    assert (train_group.dist, train_group.scale) == ("normal", math.pi)
    assert isinstance(load_generator(config["group_eval"]), CyclicGroup)


# Inheritance rules of load_yaml_config, on small configs written by the tests.
# Like the configs in configs/, they name their parent relative to the working
# directory.


def write_yaml(path, data):
    path.write_text(yaml.safe_dump(data))
    return path


def test_child_config_overrides_and_extends_its_parents(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_yaml(tmp_path / "grandparent.yaml", {"a": {"x": 1, "y": 1}, "b": [1, 2], "c": 1})
    write_yaml(tmp_path / "parent.yaml", {"inherit": "grandparent.yaml", "a": {"y": 2, "z": 2}, "c": 2})
    write_yaml(tmp_path / "child.yaml", {"inherit": "parent.yaml", "a": {"z": 3}, "b": [3]})
    # Mappings merge key by key; lists and scalars are replaced.
    assert load_yaml_config("child.yaml") == {"a": {"x": 1, "y": 2, "z": 3}, "b": [3], "c": 2}


def test_child_config_fills_an_empty_parent_section(tmp_path, monkeypatch):
    # configs/basic/base.yaml leaves group_train.param empty, which YAML loads as None.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "parent.yaml").write_text("group_train:\n    group: so2\n    param:\nempty:\nscalar: 1\n")
    write_yaml(
        tmp_path / "child.yaml",
        {
            "inherit": "parent.yaml",
            "group_train": {"param": {"dist": "uniform"}},
            "empty": {"x": 1},
            "scalar": {"y": 2},
        },
    )
    assert load_yaml_config("child.yaml") == {
        "group_train": {"group": "so2", "param": {"dist": "uniform"}},
        "empty": {"x": 1},
        "scalar": {"y": 2},
    }


def test_symmetry_config_can_set_the_training_angle_distribution(tmp_path, in_repo_root):
    from mirror.networks.group_generator import SO2Group
    from mirror.networks.factory import load_generator

    parent = symmetry_config("robosuite_cube_drop_mirror")
    param = {"dist": "uniform", "scale": math.pi}
    child = write_yaml(tmp_path / "uniform_angles.yaml", {"inherit": parent, "group_train": {"param": param}})
    config = load_yaml_config(str(child))
    train_group = load_generator(config["group_train"])
    assert type(train_group) is SO2Group
    assert (train_group.dist, train_group.scale) == ("uniform", math.pi)
    expected = resolved(parent)
    expected["group_train"]["param"] = param
    assert config == expected


def test_missing_parent_config_is_an_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_yaml(tmp_path / "child.yaml", {"inherit": "missing.yaml", "a": 1})
    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        load_yaml_config("child.yaml")
