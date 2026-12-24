"""Synthetic one-minute candle files for the tests of every project."""
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml


def make_candles(n: int = 500, *, seed: int = 42, start: int = 0, price_scale: float = 1.0,
                 gap_after: int | None = None) -> pa.Table:
    """A random walk around 30,000; ``gap_after`` skips ten minutes after that many bars."""
    rng = np.random.default_rng(seed)
    close = 30000 + np.cumsum(rng.standard_normal(n) * 20)
    timestamps = (start + np.arange(n, dtype=np.int64)) * 60
    if gap_after is not None:
        timestamps[gap_after:] += 600
    prices = {
        "open": close - rng.standard_normal(n) * 2,
        "high": close + np.abs(rng.standard_normal(n)) * 5,
        "low": close - np.abs(rng.standard_normal(n)) * 5,
        "close": close,
    }
    columns = {name: (values.astype(np.float32) * np.float32(price_scale)) for name, values in prices.items()}
    volume = (np.abs(rng.standard_normal(n)) * 100 + 10).astype(np.float32)
    return pa.table({"timestamp": timestamps, **columns, "volume": volume})


def write_months(data_dir: Path, months: list[str], n: int = 300, symbol: str = "BTCUSDT") -> list[Path]:
    """Write consecutive months of ``n`` bars in the layout the projects read."""
    folder = Path(data_dir) / symbol / "klines_1m"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, month in enumerate(months):
        paths.append(folder / f"{month}.parquet")
        pq.write_table(make_candles(n, seed=i, start=i * n), paths[-1])
    return paths


def shrink_config(config: Path, tmp_path: Path, overrides: dict) -> tuple[str, Path]:
    """Copy a project's default config, cut down to synthetic months and a small model.

    Returns the path of the copy and its checkpoint folder. Only values change,
    so a script that runs on the copy also understands the default config.
    """
    cfg = yaml.safe_load(Path(config).read_text())
    months = ["2025-01", "2025-02", "2025-03"]
    write_months(tmp_path / "data", months)
    checkpoints = tmp_path / "checkpoints"
    cfg["data"].update(data_dir=str(tmp_path / "data"), **{
        f"{split}_months": [month, month] for split, month in zip(("train", "val", "test"), months)
    })
    cfg["sequence"].update(length=32, target_horizon=10, target_threshold=0.0005)
    cfg["training"].update(device="cpu", checkpoint_dir=str(checkpoints))
    _update_known_keys(cfg, overrides)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path), checkpoints


def _update_known_keys(cfg: dict, overrides: dict) -> None:
    for key, value in overrides.items():
        if key not in cfg:
            raise KeyError(f"the default config has no {key!r}")
        if isinstance(value, dict):
            _update_known_keys(cfg[key], value)
        else:
            cfg[key] = value
