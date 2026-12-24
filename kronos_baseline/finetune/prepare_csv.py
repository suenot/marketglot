"""Convert marketglot parquet klines -> Kronos finetune CSV.

Exports the training split by default: validation, test and later months must
not get into finetuning. Kronos finetune_csv expects columns: timestamps, open,
high, low, close, volume, amount.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common.config import data_root
from kronos_baseline.klines import load_klines, split_months


def main(argv: list[str] | None = None) -> None:
    start, end = split_months("train")
    ap = argparse.ArgumentParser(description="parquet klines -> Kronos finetune CSV")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--data-root", default=data_root())
    ap.add_argument("--granularity", default="klines_1m")
    ap.add_argument("--start", default=start, help="first month (default: %(default)s, the training split)")
    ap.add_argument("--end", default=end, help="last month (default: %(default)s, the training split)")
    ap.add_argument("--days", type=int, default=0, help="keep only the last N days of the range (0 = all)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    df = load_klines(a.data_root, a.symbol, a.granularity, start=a.start, end=a.end)
    if a.days > 0:
        df = df[df["timestamps"] > df["timestamps"].max() - pd.Timedelta(days=a.days)]
    if "amount" not in df.columns:
        df["amount"] = 0.0

    out = df[["timestamps", "open", "high", "low", "close", "volume", "amount"]]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(out)} rows  {out['timestamps'].min()} .. {out['timestamps'].max()}")


if __name__ == "__main__":
    main()
