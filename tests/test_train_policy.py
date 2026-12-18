"""mirror.train_policy: which config a policy uses, and which checkpoint --eval loads."""

from pathlib import Path

import pytest

TASK = "robosuite_cube_drop"


@pytest.fixture(scope="module")
def train_policy():
    from mirror import train_policy

    return train_policy


def test_model_choices(train_policy):
    assert train_policy.BC_MODEL_CHOICES == ("bc", "discovered", "exsym")


@pytest.mark.parametrize("model", ["discovered", "exsym", "bc"])
def test_symmetry_config_is_used_when_it_exists(train_policy, in_repo_root, model):
    config = train_policy.load_experiment_config(f"{TASK}_mirror", model)
    assert config["basic"]["symmetry_model"].startswith(f"data/symmetry_models/{TASK}_mirror/")


@pytest.mark.parametrize("model", ["exsym", "bc"])
def test_bc_and_exsym_fall_back_to_the_data_collection_config(train_policy, in_repo_root, model):
    from mirror.utils.config import load_yaml_config

    config = train_policy.load_experiment_config(f"{TASK}_all", model)
    assert config == load_yaml_config(f"configs/data_collection/{TASK}_all.yaml")


def test_discovered_needs_a_symmetry_config(train_policy, in_repo_root):
    with pytest.raises(FileNotFoundError, match="needs a symmetry config"):
        train_policy.load_experiment_config(f"{TASK}_all", "discovered")


@pytest.mark.parametrize("model", ["discovered", "exsym", "bc"])
def test_unknown_experiment(train_policy, in_repo_root, model):
    with pytest.raises(FileNotFoundError):
        train_policy.load_experiment_config("robosuite_unknown_all", model)


def test_run_names(train_policy):
    assert train_policy.get_bc_run_base_name("bc", 16) == "bc"
    assert train_policy.get_bc_run_base_name("discovered", 16) == "bc_discovered_c16"
    assert train_policy.get_bc_run_base_name("exsym", 4) == "bc_exsym_c4"


def test_eval_loads_the_newest_run_that_saved_the_step(train_policy, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    exp = f"{TASK}_all"

    def make_run(name, *steps):
        for step in steps:
            checkpoint = Path("data/policy_models") / exp / name / str(step) / "policy.pt"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_bytes(b"")

    make_run("seed_1_bc_2026-01-01_00-00-00", 10_000, 300_000)  # an older complete run
    make_run("seed_1_bc_2026-02-01_00-00-00", 10_000, 300_000)  # the newest complete run
    make_run("seed_1_bc_2026-03-01_00-00-00", 10)  # a newer debug run
    make_run("seed_1_bc_exsym_c16_2026-04-01_00-00-00", 300_000)  # another policy of the same exp
    make_run("seed_10_bc_2026-04-01_00-00-00", 300_000)  # another seed

    path, run = train_policy.find_bc_checkpoint(exp, 1, "bc", 300_000)
    assert run == "seed_1_bc_2026-02-01_00-00-00"
    assert path == Path("data/policy_models") / exp / run / "300000" / "policy.pt"
    assert train_policy.find_bc_checkpoint(exp, 1, "bc", 10)[1] == "seed_1_bc_2026-03-01_00-00-00"
    assert train_policy.find_bc_checkpoint(exp, 1, "bc_exsym_c16", 300_000)[1] == "seed_1_bc_exsym_c16_2026-04-01_00-00-00"
    with pytest.raises(FileNotFoundError, match=r"Saved steps of this exp/model/seed: \[10, 10000, 300000\]"):
        train_policy.find_bc_checkpoint(exp, 1, "bc", 20_000)
    with pytest.raises(FileNotFoundError, match="train it first"):
        train_policy.find_bc_checkpoint(exp, 2, "bc", 300_000)
