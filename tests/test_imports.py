"""Every module of the repository imports in a fresh Python process."""

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def discover_modules(root):
    """Every module of the top-level packages, as dotted names."""
    modules = []
    packages = sorted(path for path in root.iterdir() if (path / "__init__.py").is_file())
    for package in packages:
        for path in sorted(package.rglob("*.py")):
            parts = path.relative_to(root).with_suffix("").parts
            if parts[-1] == "__init__":
                parts = parts[:-1]
            modules.append(".".join(parts))
    return modules


MODULES = discover_modules(REPO_ROOT)

# Imports every module named on the command line, one after the other, and
# writes {module: traceback or None} as JSON to the file named first.
IMPORT_EACH = r"""
import importlib, json, sys, traceback
results = {}
for name in sys.argv[2:]:
    try:
        importlib.import_module(name)
        results[name] = None
    except BaseException:
        results[name] = traceback.format_exc()
with open(sys.argv[1], "w") as f:
    json.dump(results, f)
"""


@pytest.fixture(scope="module")
def import_errors(run_python, tmp_path_factory):
    output = tmp_path_factory.mktemp("imports") / "results.json"
    result = run_python(IMPORT_EACH, output, *MODULES)
    assert result.returncode == 0 and output.is_file(), result.stderr[-4000:]
    return json.loads(output.read_text())


def test_discovery_finds_the_entry_points_and_packages():
    for name in ("mirror.train_policy", "mirror.networks.group_generator", "mirror.envs.vec_env", "envs.robosuite.tasks.cube_drop"):
        assert name in MODULES


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module, import_errors):
    assert import_errors[module] is None, import_errors[module]
