"""Project paths and experiment configuration."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "data"
FIGURES = ROOT / "results" / "figures"
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"

__all__ = ["ROOT", "DATA", "FIGURES", "DEFAULT_CONFIG", "load"]


def load(path: str | Path | None = None) -> dict:
    """Read an experiment configuration and make sure output folders exist."""
    for d in (DATA, FIGURES):
        d.mkdir(parents=True, exist_ok=True)
    return yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
