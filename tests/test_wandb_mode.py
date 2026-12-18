"""W&B logs offline by default, so training needs no W&B account or login."""

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINERS = (
    "mirror/symmetry/obs_feature_trainer.py",
    "mirror/symmetry/symmetry_trainer.py",
    "mirror/policies/bc_trainer.py",
)


def wandb_init_calls(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "init"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "wandb"
    ]


def test_wandb_mode_defaults_to_offline(monkeypatch):
    from mirror.utils.runtime import get_wandb_mode

    monkeypatch.delenv("WANDB_MODE", raising=False)
    assert get_wandb_mode() == "offline"
    monkeypatch.setenv("WANDB_MODE", "online")
    assert get_wandb_mode() == "online"


def test_every_wandb_run_takes_its_mode_from_get_wandb_mode():
    files = list((REPO_ROOT / "scripts").glob("*.py"))
    for package in REPO_ROOT.iterdir():
        if (package / "__init__.py").is_file():
            files += package.rglob("*.py")
    calls = {path.relative_to(REPO_ROOT).as_posix(): wandb_init_calls(path) for path in files}

    for trainer in TRAINERS:
        assert calls[trainer], f"{trainer} no longer calls wandb.init"
    for path, nodes in calls.items():
        for node in nodes:
            modes = [keyword.value for keyword in node.keywords if keyword.arg == "mode"]
            assert (
                len(modes) == 1
                and isinstance(modes[0], ast.Call)
                and isinstance(modes[0].func, ast.Name)
                and modes[0].func.id == "get_wandb_mode"
            ), f"{path}:{node.lineno}: wandb.init must pass mode=get_wandb_mode()"
