"""Read marketglot candles for Kronos."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from common.config import REPO_ROOT, load_config


def split_months(split: str) -> tuple[str, str]:
    """First and last month of the ``train``, ``val`` or ``test`` split all projects share."""
    cfg = load_config(REPO_ROOT / "token_first_transformer" / "configs" / "default.yaml")
    start, end = cfg["data"][f"{split}_months"]
    return start, end


def load_klines(data_root: str | Path, symbol: str, granularity: str = "klines_1m", *,
                start: str = "", end: str = "9999-12", max_files: int = 0) -> pd.DataFrame:
    """Candles of the months ``start..end``, or of the last ``max_files`` of them."""
    folder = Path(data_root) / symbol / granularity
    files = [f for f in sorted(folder.glob("*.parquet")) if start <= f.stem <= end][-max_files:]
    if not files:
        raise FileNotFoundError(f"no candles for {start}..{end} in {folder}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.sort_values("timestamp", ignore_index=True)
    df["timestamps"] = pd.to_datetime(df["timestamp"], unit="s")
    return df
