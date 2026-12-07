"""Static checks for the three public experiment entry points."""

from __future__ import annotations

import ast
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _function_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def test_exact_public_workflows_exist():
    expected = {
        "balance.py": "balance",
        "move_forward.py": "move_forward",
        "lift_with_turn.py": "lift_with_turn",
    }
    scripts = PROJECT_ROOT / "scripts"
    for filename, function in expected.items():
        assert function in _function_names(scripts / filename)


def test_configs_are_named_for_the_public_workflows():
    config = PROJECT_ROOT / "config"
    assert (config / "payload.json").is_file()
    assert (config / "move_forward.json").is_file()
    assert (config / "lift_with_turn.json").is_file()
    assert not (config / "reposition_optimization.json").exists()
    assert not (config / "trajectory_optimization.json").exists()
