"""Checks of the shell scripts: syntax, usage messages and the steps they run.

The scripts run in a sandbox: a copy of scripts/ and configs/ in a temporary
folder, with stub ``python``, ``python3`` and ``zip`` commands first on PATH.
The stubs record their command line instead of running anything, so no test
trains a model or touches data/ of the repository. Each script is started from
another folder, as the scripts must work from any working directory.
"""

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"

SHELL_SCRIPTS = sorted(path.name for path in SCRIPTS_DIR.glob("*.sh"))
TRAIN_SCRIPTS = (
    "train_pretrain.sh",
    "train_mirror.sh",
    "train_symgan.sh",
    "train_laligan.sh",
    "train_ablations.sh",
    "train_exsym.sh",
    "train_bc.sh",
)
OTHER_SCRIPTS = ("eval_frame_average.sh", "train_common.sh", "zip_results.sh")

ABLATIONS = ("mirror_wo_adv", "mirror_wo_id", "mirror_wo_comp", "mirror_wo_inv")
EBC_GROUP_ORDERS = (16, 8, 4, 2)
TASK = "robosuite_cube_drop"
SEED = "1"

STUB = r"""#!/usr/bin/env bash
# Test stub: records its command line instead of running the program, and fails
# when one of its arguments equals $STUB_FAIL_ON.
{ printf '%s' "${0##*/}"; printf '\t%s' "$@"; printf '\n'; } >> "$STUB_LOG"
for arg in "$@"; do
    if [ -n "${STUB_FAIL_ON:-}" ] && [ "$arg" = "$STUB_FAIL_ON" ]; then
        exit 1
    fi
done
exit 0
"""


def normalize(args):
    """("-m", "mirror.x", "--seed=1", "--group_order", "16") -> ("mirror.x", ("--group_order=16", "--seed=1"))."""
    if args and args[0] == "-m":
        args = args[1:]
    script, *rest = args
    options = []
    i = 0
    while i < len(rest):
        option = rest[i]
        if "=" not in option and i + 1 < len(rest) and not rest[i + 1].startswith("--"):
            option = f"{option}={rest[i + 1]}"
            i += 1
        options.append(option)
        i += 1
    return script, tuple(sorted(options))


def call(script, **options):
    """An expected Python call; True adds a flag, and False and None add nothing."""
    args = [
        f"--{key}" if value is True else f"--{key}={value}"
        for key, value in options.items()
        if value is not False and value is not None
    ]
    return script, tuple(sorted(args))


@dataclass
class Sandbox:
    root: Path
    workdir: Path
    log: Path
    env: dict

    def run(self, script, *args, fail_on=None):
        env = dict(self.env, STUB_FAIL_ON=fail_on or "")
        return subprocess.run(
            ["bash", str(self.root / "scripts" / script), *args],
            cwd=self.workdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    def calls(self):
        """Every recorded stub call, as a list of words."""
        if not self.log.is_file():
            return []
        return [line.split("\t") for line in self.log.read_text().splitlines()]

    def python_calls(self):
        """The recorded Python calls, normalized like ``call``."""
        return [normalize(args[1:]) for args in self.calls() if args[0] in ("python", "python3")]

    def marker(self, mode, task=TASK, seed=SEED):
        return self.root / "data" / "datasets" / f"{task}_all" / f"seed_{seed}" / f"pretrain_{mode}.done"

    def write_marker(self, mode):
        marker = self.marker(mode)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(f"task={TASK}\nseed={SEED}\nmode={mode}\n")


@pytest.fixture
def sandbox(tmp_path, child_env):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "scripts").mkdir()
    for name in SHELL_SCRIPTS:
        shutil.copy2(SCRIPTS_DIR / name, root / "scripts" / name)
    shutil.copytree(REPO_ROOT / "configs", root / "configs")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("python", "python3", "zip"):
        (bin_dir / name).write_text(STUB)
        (bin_dir / name).chmod(0o755)

    workdir = tmp_path / "elsewhere"
    workdir.mkdir()
    env = child_env()
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    env["STUB_LOG"] = str(tmp_path / "stub.log")
    for name in ("BASH_ENV", "ENV", "CDPATH"):
        env.pop(name, None)
    return Sandbox(root, workdir, tmp_path / "stub.log", env)


# ----------------------------- Syntax ---------------------------------------


def test_release_scripts():
    assert SHELL_SCRIPTS == sorted(TRAIN_SCRIPTS + OTHER_SCRIPTS)


@pytest.mark.parametrize("script", SHELL_SCRIPTS)
def test_bash_syntax(script):
    result = subprocess.run(["bash", "-n", str(SCRIPTS_DIR / script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("script", SHELL_SCRIPTS)
def test_script_stops_at_the_first_failure(script):
    assert "set -euo pipefail" in (SCRIPTS_DIR / script).read_text()


# ----------------------------- Usage messages -------------------------------


@pytest.mark.parametrize("args", [[], [TASK]], ids=["no-arguments", "no-seed"])
@pytest.mark.parametrize("script", TRAIN_SCRIPTS)
def test_train_script_usage_when_arguments_are_missing(sandbox, script, args):
    result = sandbox.run(script, *args)
    assert result.returncode == 2
    assert "Error: expected a task and a seed" in result.stderr
    assert f"Usage: bash {script} <task> <seed> [--debug]" in result.stderr
    assert sandbox.calls() == []


BAD_TRAIN_ARGUMENTS = {
    "unknown-task": (["robosuite_unknown", SEED], "unknown task 'robosuite_unknown'"),
    "task-with-path": (["../robosuite_cube_drop", SEED], "unknown task"),
    "seed-not-integer": ([TASK, "one"], "the seed must be a non-negative integer"),
    "extra-argument": ([TASK, SEED, "2"], "expected a task and a seed"),
    "unknown-option": ([TASK, SEED, "--fast"], "unknown option '--fast'"),
}


@pytest.mark.parametrize("case", BAD_TRAIN_ARGUMENTS)
@pytest.mark.parametrize("script", TRAIN_SCRIPTS)
def test_train_script_rejects_bad_arguments(sandbox, script, case):
    args, message = BAD_TRAIN_ARGUMENTS[case]
    result = sandbox.run(script, *args)
    assert result.returncode == 2
    assert message in result.stderr
    assert f"Usage: bash {script}" in result.stderr
    assert sandbox.calls() == []


@pytest.mark.parametrize("flag", ["-h", "--help"])
@pytest.mark.parametrize("script", TRAIN_SCRIPTS + ("eval_frame_average.sh", "zip_results.sh"))
def test_help(sandbox, script, flag):
    result = sandbox.run(script, flag)
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith(f"Usage: bash {script}")
    assert sandbox.calls() == []


BAD_ARGUMENTS = {
    "eval_frame_average.sh": {
        "no-arguments": ([], "--exp, --seed and --model are required"),
        "no-model": (["--exp", f"{TASK}_all", "--seed", SEED], "--exp, --seed and --model are required"),
        "old-model-name": (["--exp", f"{TASK}_all", "--seed", SEED, "--model", "mlp"], "--model must be discovered, exsym or bc"),
        "missing-value": (["--exp"], "--exp needs a value"),
        "seed-not-integer": (["--exp", f"{TASK}_all", "--seed", "one", "--model", "bc"], "the seed must be a non-negative integer"),
    },
    "zip_results.sh": {
        "missing-value": (["--output_dir"], "--output_dir needs a value"),
        "missing-folder": (["--output_dir", "does-not-exist"], "does not exist"),
        "unknown-option": (["--all"], "unknown argument '--all'"),
    },
}


@pytest.mark.parametrize(
    "script, case",
    [(script, case) for script, cases in BAD_ARGUMENTS.items() for case in cases],
)
def test_script_rejects_bad_arguments(sandbox, script, case):
    args, message = BAD_ARGUMENTS[script][case]
    result = sandbox.run(script, *args)
    assert result.returncode == 2
    assert message in result.stderr
    assert f"Usage: bash {script}" in result.stderr
    assert sandbox.calls() == []


def test_train_common_is_not_run_directly(sandbox):
    result = sandbox.run("train_common.sh")
    assert result.returncode == 2
    assert "only holds shared helpers" in result.stderr


# ----------------------------- Steps of the training scripts ----------------


def pretraining(debug):
    return [
        call(script, exp=f"{TASK}_all", seed=SEED, debug=debug)
        for script in ("mirror.collect_data", "mirror.train_obs_feature", "mirror.add_obs_feature")
    ]


def symmetry_training(exp, debug):
    return [call("mirror.train_symmetry", exp=exp, seed=SEED, debug=debug)]


def symmetry_figures(exp, debug):
    common = dict(exp=exp, seed=SEED, model="discovered", debug=debug, group_order=4)
    return [call("mirror.eval_symmetry", **common, visualize=True), call("mirror.eval_symmetry", **common, invariance=True)]


def symmetry_scores(exp, debug):
    # --debug uses small group orders; the full runs use C256 and C16 as in the paper.
    score_order, compatibility_order = (8, 4) if debug else (256, 16)
    common = dict(exp=exp, seed=SEED, model="discovered", debug=debug)
    return [
        call("mirror.eval_symmetry", **common, invariance=True, group_order=score_order),
        call("mirror.eval_symmetry", **common, invertibility=True, group_order=score_order),
        call("mirror.eval_symmetry", **common, compatibility=True, group_order=compatibility_order),
    ]


def policies(exp, model, debug, group_orders=EBC_GROUP_ORDERS):
    """Training and then evaluation of one policy per group order."""
    return [
        call("mirror.train_policy", exp=exp, seed=SEED, model=model, group_order=order, debug=debug, eval=evaluate)
        for order in group_orders
        for evaluate in (False, True)
    ]


def expected_calls(script, debug):
    method = script[len("train_"):-len(".sh")]
    if method == "pretrain":
        return pretraining(debug)
    if method in ("mirror", "symgan", "laligan"):
        exp = f"{TASK}_{method}"
        return (
            pretraining(debug)
            + symmetry_training(exp, debug)
            + symmetry_figures(exp, debug)
            + policies(exp, "discovered", debug)
            + symmetry_scores(exp, debug)
        )
    if method == "ablations":
        calls = pretraining(debug)
        for suffix in ABLATIONS:  # no policies, as in the paper
            calls += symmetry_training(f"{TASK}_{suffix}", debug) + symmetry_scores(f"{TASK}_{suffix}", debug)
        return calls
    if method == "exsym":
        return pretraining(debug) + policies(f"{TASK}_all", "exsym", debug)
    if method == "bc":
        return pretraining(debug) + policies(f"{TASK}_all", "bc", debug, group_orders=(None,))
    raise ValueError(script)


def check_order(calls):
    """A symmetry model is trained before it is used, and a policy before it is evaluated."""
    symmetry_models, trained_policies = set(), set()
    for script, options in calls:
        values = dict(option.split("=", 1) for option in options if "=" in option)
        if script == "mirror.train_symmetry":
            symmetry_models.add(values["--exp"])
        if script == "mirror.eval_symmetry" or (script == "mirror.train_policy" and values["--model"] == "discovered"):
            assert values["--exp"] in symmetry_models, f"{script} {options} runs before its symmetry model is trained"
        if script == "mirror.train_policy":
            policy = tuple(option for option in options if option != "--eval")
            if "--eval" in options:
                assert policy in trained_policies, f"{options} is evaluated before it is trained"
            trained_policies.add(policy)


@pytest.mark.parametrize("debug", [False, True], ids=["full", "debug"])
@pytest.mark.parametrize("script", TRAIN_SCRIPTS)
def test_train_script_runs_every_step(sandbox, script, debug):
    """From a fresh checkout, a script runs the shared pretraining, then each of its steps once."""
    mode = "debug" if debug else "full"
    result = sandbox.run(script, TASK, SEED, *(["--debug"] if debug else []))
    assert result.returncode == 0, result.stderr
    calls = sandbox.python_calls()
    assert sorted(calls) == sorted(expected_calls(script, debug))
    assert calls[:3] == pretraining(debug)
    check_order(calls)
    assert sandbox.marker(mode).read_text().splitlines()[:3] == [f"task={TASK}", f"seed={SEED}", f"mode={mode}"]
    assert not any(sandbox.workdir.iterdir()), "the script wrote into the working directory"


@pytest.mark.parametrize(
    "mode, existing_marker, runs_pretraining",
    [
        ("full", None, True),
        ("full", "debug", True),  # a debug pretraining never counts for a full run
        ("full", "full", False),
        ("debug", None, True),
        ("debug", "debug", False),
        ("debug", "full", False),  # a finished full pretraining also serves debug runs
    ],
)
def test_pretraining_runs_unless_completed(sandbox, mode, existing_marker, runs_pretraining):
    if existing_marker:
        sandbox.write_marker(existing_marker)
    debug = mode == "debug"
    result = sandbox.run("train_bc.sh", TASK, SEED, *(["--debug"] if debug else []))
    assert result.returncode == 0, result.stderr
    calls = sandbox.python_calls()
    assert (calls[:3] == pretraining(debug)) == runs_pretraining
    assert calls[-2:] == policies(f"{TASK}_all", "bc", debug, group_orders=(None,))
    if runs_pretraining:
        # train_pretrain.sh removes the markers of both modes before it starts.
        assert sandbox.marker(mode).is_file()
        assert not sandbox.marker("debug" if mode == "full" else "full").exists()


def test_failed_pretraining_stops_the_script_and_leaves_no_marker(sandbox):
    sandbox.write_marker("debug")
    result = sandbox.run("train_bc.sh", TASK, SEED, fail_on="mirror.train_obs_feature")
    assert result.returncode != 0
    assert [script for script, _ in sandbox.python_calls()] == ["mirror.collect_data", "mirror.train_obs_feature"]
    assert not sandbox.marker("full").exists()
    assert not sandbox.marker("debug").exists()


def test_eval_frame_average_evaluates_every_subgroup(sandbox):
    exp = f"{TASK}_mirror"
    result = sandbox.run("eval_frame_average.sh", "--exp", exp, "--seed", SEED, "--model", "discovered")
    assert result.returncode == 0, result.stderr
    assert sandbox.python_calls() == [
        call("mirror.train_policy", exp=exp, seed=SEED, model="discovered", group_order=order, eval=True)
        for order in EBC_GROUP_ORDERS
    ]


def test_eval_frame_average_forwards_its_options(sandbox):
    exp = f"{TASK}_all"
    result = sandbox.run(
        "eval_frame_average.sh", f"--exp={exp}", "--seed=2", "--model=bc", "--debug", "--checkpoint_step", "10", "--num_envs=2"
    )
    assert result.returncode == 0, result.stderr
    assert sandbox.python_calls() == [
        call("mirror.train_policy", exp=exp, seed=2, model="bc", eval=True, debug=True, checkpoint_step=10, num_envs=2)
    ]
