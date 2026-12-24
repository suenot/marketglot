"""Download Binance one-minute candles into the layout every project reads.

Source: the public archive at data.binance.vision. Every monthly zip is checked
against the published SHA-256 before it is converted. The result is one Parquet
file per month: <out>/<SYMBOL>/klines_1m/YYYY-MM.parquet, by default in the folder
from MARKETGLOT_DATA or in <repo>/data.

    python -m common.download_klines --start 2023-02 --end 2026-02
"""
from __future__ import annotations

import argparse
import hashlib
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from common.config import data_root

BASE_URL = "https://data.binance.vision/data"
MARKETS = {"um": "futures/um", "spot": "spot"}
RAW_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]
ATTEMPTS = 8
RETRY_SECONDS = 5


def month_range(start: str, end: str) -> list[str]:
    return [str(p) for p in pd.period_range(start, end, freq="M")]


def to_microseconds(values: np.ndarray) -> np.ndarray:
    """Binance publishes milliseconds, and microseconds for spot since 2025."""
    values = values.astype(np.int64)
    return np.where(values < 10**14, values * 1000, values)


def read_url(url: str) -> bytes:
    """Content of a small file; a broken connection is tried again, a missing file is an error."""
    for _ in range(ATTEMPTS):
        try:
            with urlopen(url, timeout=120) as response:
                return response.read()
        except HTTPError as error:
            if error.code < 500:
                raise
        except (OSError, HTTPException):
            pass
        time.sleep(RETRY_SECONDS)
    raise OSError(f"could not download {url}")


def fetch_archive(url: str) -> tuple[bytes, str]:
    """An archive that matches its published SHA-256, and that checksum."""
    name, payload = url.rsplit("/", 1)[-1], read_url(url)
    try:
        expected = read_url(f"{url}.CHECKSUM").decode().split()[0]
    except HTTPError as error:
        raise ValueError(f"{name} has no published checksum") from error
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"checksum mismatch for {name}")
    return payload, expected


def parse_archive(payload: bytes) -> pa.Table:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        raw = archive.read(archive.namelist()[0])
    header = 0 if raw[:9] == b"open_time" else None
    frame = pd.read_csv(io.BytesIO(raw), header=header, names=RAW_COLUMNS)
    ts_us = to_microseconds(frame["open_time"].to_numpy())
    if np.any(np.diff(ts_us) <= 0):
        raise ValueError("candles are not strictly ordered by time")
    columns = {"ts_us": ts_us, "timestamp": ts_us // 1_000_000}
    for name in ("open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume"):
        columns[name] = frame[name].to_numpy(dtype=np.float64)
    columns["trades"] = frame["trades"].to_numpy(dtype=np.int64)
    return pa.table(columns)


def fetch_month(symbol: str, month: str, market: str, out_dir: Path) -> Path:
    target = out_dir / symbol / "klines_1m" / f"{month}.parquet"
    if target.exists():
        return target
    name = f"{symbol}-1m-{month}.zip"
    url = f"{BASE_URL}/{MARKETS[market]}/monthly/klines/{symbol}/1m/{name}"
    payload, expected = fetch_archive(url)
    table = parse_archive(payload).replace_schema_metadata(
        {"source": url, "sha256": expected, "market": market}
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    pq.write_table(table, partial)
    partial.replace(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--start", required=True, help="first month, YYYY-MM")
    parser.add_argument("--end", required=True, help="last month, YYYY-MM")
    parser.add_argument("--market", choices=sorted(MARKETS), default="um")
    parser.add_argument("--out", type=Path, default=data_root())
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    months = month_range(args.start, args.end)
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(fetch_month, args.symbol, m, args.market, args.out) for m in months]
        for month, job in zip(months, jobs):
            rows = pq.read_metadata(job.result()).num_rows
            expected = pd.Period(month).days_in_month * 1440
            note = "" if rows == expected else f"  missing {expected - rows} minutes"
            print(f"{month}: {rows} candles{note}")


if __name__ == "__main__":
    main()
