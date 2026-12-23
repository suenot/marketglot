"""Where candles live and how project configs are read."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def data_root() -> Path:
    """Folder with <SYMBOL>/klines_1m/YYYY-MM.parquet: MARKETGLOT_DATA or <repo>/data."""
    return Path(os.environ.get("MARKETGLOT_DATA") or REPO_ROOT / "data")


def load_config(path: str | Path) -> dict:
    """Read a project config. A config without data.data_dir uses data_root()."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if "data" in cfg:
        cfg["data"].setdefault("data_dir", str(data_root()))
    return cfg
