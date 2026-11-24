"""Shared scenario loading and validation helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO_PATH = PROJECT_ROOT / "scenarios.json"


def load_scenarios(path: str | Path | None = None) -> dict[str, Any]:
    """Load the centrally managed scenario JSON file."""
    scenario_path = Path(path) if path else DEFAULT_SCENARIO_PATH
    with scenario_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def require_positive(name: str, value: float) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")


def require_fraction(name: str, value: float, *, allow_one: bool = True) -> None:
    upper_ok = value <= 1 if allow_one else value < 1
    if value < 0 or not upper_ok:
        boundary = "[0, 1]" if allow_one else "[0, 1)"
        raise ValueError(f"{name} must be in {boundary}")
