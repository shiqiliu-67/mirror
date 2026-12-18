"""The Python entry points print their help, and their usage when arguments are missing.

Each entry point runs in a fresh interpreter whose working directory is an
empty temporary folder, so a run that went past argument parsing would fail
on the missing configs instead of writing into the repository.
"""

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# The entry points run as python -m mirror.<name>.
ENTRY_POINTS = sorted(f"mirror.{path.stem}" for path in (REPO_ROOT / "mirror").glob("*.py") if path.stem != "__init__")

# Calls main() of a module with the given command lines and prints, for each,
# the exit code and the output, after RESULT=.
RUN_MAIN = r"""
import contextlib, importlib, io, json, sys
name, cases = sys.argv[1], json.loads(sys.argv[2])
module = importlib.import_module(name)
report = {}
for case, argv in cases.items():
    sys.argv = [name.rsplit(".", 1)[-1] + ".py", *argv]
    out, err = io.StringIO(), io.StringIO()
    code = "returned"
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            module.main()
        except SystemExit as exc:
            code = exc.code
        except Exception as exc:
            code = f"raised {exc!r}"
    report[case] = {"code": code, "stdout": out.getvalue(), "stderr": err.getvalue()}
print("RESULT=" + json.dumps(report))
"""

CASES = {name: {"missing": [], "help": ["--help"]} for name in ENTRY_POINTS}


@pytest.fixture(scope="module")
def reports(run_python_jobs, tmp_path_factory):
    workdir = tmp_path_factory.mktemp("empty_workdir")
    jobs = {name: (RUN_MAIN, (name, json.dumps(cases))) for name, cases in CASES.items()}
    results = run_python_jobs(jobs, cwd=workdir)
    reports = {}
    for name, process in results.items():
        lines = [line for line in process.stdout.splitlines() if line.startswith("RESULT=")]
        assert lines, f"{name} failed (exit code {process.returncode}):\n{process.stderr[-4000:]}"
        reports[name] = json.loads(lines[-1][len("RESULT="):])
    assert not any(workdir.iterdir()), "an entry point wrote into its working directory"
    return reports


@pytest.mark.parametrize("name", sorted(CASES))
def test_help(name, reports):
    report = reports[name]["help"]
    assert report["code"] == 0, report
    assert report["stdout"].startswith("usage: ")


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_usage_when_arguments_are_missing(name, reports):
    report = reports[name]["missing"]
    assert report["code"] == 2, report
    assert report["stderr"].startswith("usage: ")
    assert "the following arguments are required: --exp" in report["stderr"]
