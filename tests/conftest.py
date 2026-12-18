"""Shared setup for the test suite.

Run the suite from the repository root:

    python -m pytest -q tests

It runs on the CPU in under a minute and needs no GPU, no W&B account and
nothing under data/ or evaluation_results/.
"""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Make the packages (mirror, envs) importable, whatever the working directory is.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The environment of child processes, captured before any test imports
# robosuite: importing robosuite sets MUJOCO_GL in this process.
_BASE_ENV = dict(os.environ)


def _child_env(**overrides):
    """Environment for child processes.

    W&B is disabled and matplotlib draws off-screen unless the caller's
    environment says otherwise. The repository root and scripts/ are on
    PYTHONPATH.
    """
    env = dict(_BASE_ENV)
    env.setdefault("WANDB_MODE", "disabled")
    env.setdefault("MPLBACKEND", "Agg")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), _BASE_ENV.get("PYTHONPATH")]))
    env.update(overrides)
    return env


def _run_python(code, *args, cwd=REPO_ROOT, timeout=300):
    """Run ``python -c code args...`` in a fresh interpreter."""
    return subprocess.run(
        [sys.executable, "-c", code, *map(str, args)],
        cwd=cwd,
        env=_child_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _run_python_jobs(jobs, cwd=REPO_ROOT):
    """Run ``{name: (code, args)}`` jobs in parallel, each in a fresh interpreter.

    Returns:
        Mapping from job name to its ``subprocess.CompletedProcess``.
    """
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # not available on macOS
        cpus = os.cpu_count() or 1
    with ThreadPoolExecutor(max_workers=max(1, min(8, cpus))) as pool:
        futures = {name: pool.submit(_run_python, code, *args, cwd=cwd) for name, (code, args) in jobs.items()}
        return {name: future.result() for name, future in futures.items()}


@pytest.fixture(scope="session")
def child_env():
    """Function that returns the environment for child processes, with overrides."""
    return _child_env


@pytest.fixture(scope="session")
def run_python():
    """Function that runs a Python snippet in a fresh interpreter."""
    return _run_python


@pytest.fixture(scope="session")
def run_python_jobs():
    """Function that runs several Python snippets in parallel fresh interpreters."""
    return _run_python_jobs


@pytest.fixture
def in_repo_root(monkeypatch):
    """Run the test from the repository root, where the config paths resolve."""
    monkeypatch.chdir(REPO_ROOT)
    return REPO_ROOT
