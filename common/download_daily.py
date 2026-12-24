"""Download the depth of the book and the open interest that Binance publishes by day.

Source: the daily archives at data.binance.vision, each checked against its published SHA-256.
The days of a month become one Parquet file, with one row per published moment:

    bookDepth  <out>/<SYMBOL>/book_depth/YYYY-MM.parquet  about two rows a minute
    metrics    <out>/<SYMBOL>/metrics/YYYY-MM.parquet     one row in five minutes

The rows keep the time and the gaps of the source. What was known at the close of a candle is
decided by the reader (baselines.book_and_interest).

    python -m common.download_daily --start 2023-02 --end 2026-02
"""
from __future__ import annotations

import argparse
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from common.config import data_root
from common.download_klines import BASE_URL, fetch_archive, month_range

DAY_US = 86_400_000_000
# A day that is missing for this long is a gap of the archive; a younger one may still be published.
GAP_AFTER = pd.Timedelta(days=30)
LEVELS = (1, 2, 3, 4, 5)  # percent from the price; the level 0.2 exists only since 2026
METRICS = {
    "sum_open_interest": "open_interest",
    "sum_open_interest_value": "open_interest_usd",
    "count_toptrader_long_short_ratio": "top_accounts_ratio",
    "sum_toptrader_long_short_ratio": "top_positions_ratio",
    "count_long_short_ratio": "accounts_ratio",
    "sum_taker_long_short_vol_ratio": "taker_ratio",
}


def read_day(payload: bytes, time_column: str) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        frame = pd.read_csv(io.BytesIO(archive.read(archive.namelist()[0])))
    frame["ts_us"] = pd.to_datetime(frame[time_column]).astype("datetime64[us]").astype("int64")
    return frame


def parse_book_depth(payload: bytes) -> pd.DataFrame:
    """One row per snapshot: orders between the price and ``level`` percent below (bid) or above it (ask)."""
    frame = read_day(payload, "timestamp")
    wide = frame.pivot(index="ts_us", columns="percentage", values=["notional", "depth"])
    book = {}
    for name, unit in (("notional", "usd"), ("depth", "quantity")):
        for side, sign in (("bid", -1), ("ask", 1)):
            for level in LEVELS:
                column = (name, sign * level)
                if column not in wide or wide[column].isna().any():
                    raise ValueError(f"a snapshot does not have all levels: {sign * level}% is missing")
                book[f"{side}_{unit}_{level}"] = wide[column]
    return pd.DataFrame(book).astype(np.float64).reset_index()


def parse_metrics(payload: bytes) -> pd.DataFrame:
    """One row per moment, in order of time: since the end of 2023 the source is not sorted."""
    frame = read_day(payload, "create_time").rename(columns=METRICS)
    frame[list(METRICS.values())] = frame[list(METRICS.values())].astype(np.float64)
    return frame[["ts_us", *METRICS.values()]].sort_values("ts_us", ignore_index=True)


KINDS = {"bookDepth": ("book_depth", parse_book_depth), "metrics": ("metrics", parse_metrics)}


def fetch_day(kind: str, symbol: str, day: str) -> pd.DataFrame | None:
    """Rows of one day, or None when the day was never published."""
    url = f"{BASE_URL}/futures/um/daily/{kind}/{symbol}/{symbol}-{kind}-{day}.zip"
    try:
        payload, _ = fetch_archive(url)
    except HTTPError as error:
        if error.code == 404:
            return None
        raise
    rows = KINDS[kind][1](payload)
    if (rows["ts_us"] // DAY_US != pd.Timestamp(day).value // 1000 // DAY_US).any():
        raise ValueError(f"{kind} of {day} has rows of another day")
    return rows


def fetch_month(kind: str, symbol: str, month: str, out_dir: Path, workers: int = 8) -> Path:
    target = out_dir / symbol / KINDS[kind][0] / f"{month}.parquet"
    if target.exists():
        return target
    period = pd.Period(month)
    days = [f"{month}-{day:02d}" for day in range(1, period.days_in_month + 1)]
    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(lambda day: fetch_day(kind, symbol, day), days))
    missing = [day for day, part in zip(days, parts) if part is None]
    recent = (pd.Timestamp.now("UTC") - GAP_AFTER).strftime("%Y-%m-%d")
    awaited = [day for day in missing if day > recent]
    if awaited:
        raise ValueError(f"{kind} of {month} is not complete: {awaited[0]} is not published yet")
    if len(missing) == len(days):
        raise ValueError(f"{kind} has no data for {month}")
    rows = pd.concat([part for part in parts if part is not None], ignore_index=True)
    if (np.diff(rows["ts_us"]) <= 0).any():
        raise ValueError(f"{kind} of {month} has repeated moments")
    table = pa.Table.from_pandas(rows, preserve_index=False).replace_schema_metadata(
        {"source": f"{BASE_URL}/futures/um/daily/{kind}/{symbol}/", "missing_days": ",".join(missing)}
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    pq.write_table(table, partial)
    partial.replace(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--start", required=True, help="first month, YYYY-MM")
    parser.add_argument("--end", required=True, help="last month, YYYY-MM")
    parser.add_argument("--kinds", nargs="+", choices=sorted(KINDS), default=sorted(KINDS))
    parser.add_argument("--out", type=Path, default=data_root())
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    for kind in args.kinds:
        for month in month_range(args.start, args.end):
            path = fetch_month(kind, args.symbol, month, args.out, args.workers)
            missing = pq.read_schema(path).metadata[b"missing_days"].decode()
            ts_us = pq.read_table(path, columns=["ts_us"])["ts_us"].to_numpy()
            longest = np.diff(ts_us).max() / 60_000_000
            note = f", days never published: {missing}" if missing else ""
            print(f"{kind} {month}: {len(ts_us)} rows, longest gap {longest:.0f} minutes{note}", flush=True)


if __name__ == "__main__":
    main()
