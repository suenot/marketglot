"""Download Binance trades and keep their order flow, one row per minute.

Source: the monthly ``aggTrades`` archives at data.binance.vision, checked against the
published SHA-256. An archive holds up to a gigabyte, so it is deleted once the minutes are
saved to <out>/<SYMBOL>/flow_1m/YYYY-MM.parquet. The rows line up with the candles of
common.download_klines.

    python -m common.download_flow --start 2023-02 --end 2026-02
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from common.config import data_root
from common.download_klines import BASE_URL, MARKETS, month_range, to_microseconds

RAW_COLUMNS = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]
MINUTE_US = 60_000_000
SECOND_US = 1_000_000
LATE_US = 50 * SECOND_US  # the last ten seconds of a minute
SIZE_EDGES = np.array([1e3, 1e4, 1e5, 1e6])  # dollars; five groups, from below 1k to above 1M
LEVELS = 1e4  # a footprint level is one basis point of the price
IMBALANCE = 3  # a level counts when one side traded more than three times the other
ATTEMPTS = 20
RETRY_SECONDS = 5


def minute_flow(ts_us: np.ndarray, price: np.ndarray, quantity: np.ndarray, sell: np.ndarray,
                previous_price: float) -> pd.DataFrame:
    """Order flow of whole minutes, from the minute of the first trade to that of the last.

    ``sell`` marks trades where the seller was the taker. ``previous_price`` is the last price
    before the first trade.
    """
    first = ts_us[0] // MINUTE_US
    minute = ts_us // MINUTE_US - first
    n = int(minute[-1]) + 1
    usd = price * quantity
    side = sell.astype(np.int64)

    def total(weights: np.ndarray | None, key: np.ndarray, keys: int) -> np.ndarray:
        return np.bincount(minute * keys + key, weights, minlength=n * keys).reshape(n, keys)

    flow = {"ts_us": (first + np.arange(n)) * MINUTE_US}
    flow["buy_volume"], flow["sell_volume"] = total(quantity, side, 2).T
    flow["buy_trades"], flow["sell_trades"] = total(None, side, 2).T.astype(np.float64)

    group = np.searchsorted(SIZE_EDGES, usd, side="right")
    by_size = total(usd, 2 * group + side, 2 * len(SIZE_EDGES) + 2)
    for i in range(len(SIZE_EDGES) + 1):
        flow[f"usd_buy_{i}"], flow[f"usd_sell_{i}"] = by_size[:, 2 * i], by_size[:, 2 * i + 1]
    flow["usd_buy_late"], flow["usd_sell_late"] = total(usd * (ts_us % MINUTE_US >= LATE_US), side, 2).T

    low, high = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(low, minute, price)
    np.maximum.at(high, minute, price)
    # Twice the distance from the middle of the minute, so a minute with one price is in no zone.
    place, width = 2 * price - low[minute] - high[minute], high[minute] - low[minute]
    flow["usd_buy_high"], flow["usd_sell_high"] = total(usd * ((width > 0) & (place >= width / 2)), side, 2).T
    flow["usd_buy_low"], flow["usd_sell_low"] = total(usd * ((width > 0) & (place <= -width / 2)), side, 2).T

    level = np.floor(np.log(price) * LEVELS).astype(np.int64)
    lowest = level.min()
    levels = int(level.max() - lowest) + 1
    book = total(usd, 2 * (level - lowest) + side, 2 * levels).reshape(n, levels, 2)
    poc = np.exp((book.sum(axis=2).argmax(axis=1) + lowest + 0.5) / LEVELS)
    flow["poc"] = np.where(np.isfinite(low), poc, np.nan)
    bought, sold = book[:, :, 0], book[:, :, 1]
    flow["imbalance_levels"] = ((bought > IMBALANCE * sold).sum(axis=1)
                                - (sold > IMBALANCE * bought).sum(axis=1)).astype(np.float64)

    second = ts_us // SECOND_US - first * 60
    last_trade = np.full(n * 60, -1)
    last_trade[second] = np.arange(len(second))  # a repeated index keeps its last value
    last_trade = np.maximum.accumulate(last_trade)
    log_price = np.log(np.where(last_trade >= 0, price[last_trade], previous_price))
    returns = np.diff(log_price, prepend=np.log(previous_price)).reshape(n, 60)
    slow = np.diff(log_price[9::10], prepend=np.log(previous_price)).reshape(n, 6)
    signed = np.bincount(second, usd * (1 - 2 * side), minlength=n * 60).reshape(n, 60)
    flow["rv_1s"], flow["rv_10s"] = (returns**2).sum(axis=1), (slow**2).sum(axis=1)
    flow["flow_squared"], flow["flow_return"] = (signed**2).sum(axis=1), (signed * returns).sum(axis=1)
    return pd.DataFrame(flow)


def read_trades(path: Path, block_size: int):
    """Yield (ts_us, price, quantity, sell) arrays of an archive, block by block."""
    with zipfile.ZipFile(path) as archive:
        name = archive.namelist()[0]
        with archive.open(name) as stream:
            header = stream.read(len(RAW_COLUMNS[0])) == RAW_COLUMNS[0].encode()
        with archive.open(name) as stream:
            reader = pacsv.open_csv(
                stream,
                read_options=pacsv.ReadOptions(column_names=RAW_COLUMNS, skip_rows=int(header), block_size=block_size),
                convert_options=pacsv.ConvertOptions(
                    include_columns=["transact_time", "price", "quantity", "is_buyer_maker"],
                    column_types={"transact_time": pa.int64(), "price": pa.float64(), "quantity": pa.float64(),
                                  "is_buyer_maker": pa.bool_()},
                ),
            )
            for batch in reader:
                if len(batch):
                    ts, price, quantity, sell = (c.to_numpy(zero_copy_only=False) for c in batch.columns)
                    yield to_microseconds(ts), price, quantity, sell


def read_month(path: Path, block_size: int = 1 << 26) -> pd.DataFrame:
    """Order flow of every minute of the month in a monthly archive."""
    parts, rest, previous_price = [], None, None
    for block in read_trades(path, block_size):
        if rest is not None:
            block = tuple(np.concatenate(pair) for pair in zip(rest, block))
        ts_us, price = block[0], block[1]
        if np.any(np.diff(ts_us) < 0):
            raise ValueError("trades are not ordered by time")
        previous_price = price[0] if previous_price is None else previous_price
        # The last minute may continue in the next block.
        whole = np.searchsorted(ts_us, ts_us[-1] // MINUTE_US * MINUTE_US)
        if whole:
            parts.append(minute_flow(*(column[:whole] for column in block), previous_price))
            previous_price = price[whole - 1]
        rest = tuple(column[whole:] for column in block)
    if rest is None:
        raise ValueError("the archive has no trades")
    parts.append(minute_flow(*rest, previous_price))
    flow = pd.concat(parts, ignore_index=True).set_index("ts_us")

    month = pd.Timestamp(flow.index[0], unit="us").to_period("M")
    start, end = (edge.start_time.value // 1000 for edge in (month, month + 1))
    if flow.index[-1] >= end:
        raise ValueError(f"trades after the end of the month {month}")
    flow = flow.reindex(pd.RangeIndex(start, end, MINUTE_US, name="ts_us"))
    flow["poc"] = flow["poc"].ffill().bfill()
    return flow.fillna(0.0).reset_index()


def sha256_of(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(url: str, target: Path) -> None:
    """Save a large file; a broken connection continues where it stopped."""
    partial = target.with_name(target.name + ".part")
    for _ in range(ATTEMPTS):
        done = partial.stat().st_size if partial.exists() else 0
        try:
            with urlopen(Request(url, headers={"Range": f"bytes={done}-"}), timeout=60) as response:
                size = done + int(response.headers["Content-Length"])
                with partial.open("ab") as file:
                    shutil.copyfileobj(response, file, 1 << 20)
        except OSError as error:
            print(f"{target.name}: {error}, trying again", flush=True)
        else:
            if partial.stat().st_size == size:
                partial.replace(target)
                return
        time.sleep(RETRY_SECONDS)
    raise OSError(f"could not download {url}")


def fetch_month(symbol: str, month: str, market: str, out_dir: Path, keep_raw: bool = False) -> Path:
    target = out_dir / symbol / "flow_1m" / f"{month}.parquet"
    if target.exists():
        return target
    name = f"{symbol}-aggTrades-{month}.zip"
    url = f"{BASE_URL}/{MARKETS[market]}/monthly/aggTrades/{symbol}/{name}"
    archive = out_dir / symbol / "aggTrades" / name
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        download(url, archive)
    with urlopen(f"{url}.CHECKSUM", timeout=60) as response:
        expected = response.read().decode().split()[0]
    if sha256_of(archive) != expected:
        archive.unlink()
        raise ValueError(f"checksum mismatch for {name}")

    table = pa.Table.from_pandas(read_month(archive), preserve_index=False).replace_schema_metadata(
        {"source": url, "sha256": expected, "market": market}
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    pq.write_table(table, partial)
    partial.replace(target)
    if not keep_raw:
        archive.unlink()
    return target


def difference_from_candles(flow: pd.DataFrame, candles: pd.DataFrame) -> float:
    """Largest relative difference of a day's volume, total or bought, from the candles.

    Single minutes differ by a few percent: a trade near the edge of a minute can be counted in
    the next candle. Whole days must agree.
    """
    if not np.array_equal(flow["ts_us"], candles["ts_us"]):
        raise ValueError("the order flow and the candles do not cover the same minutes")
    day = flow["ts_us"].to_numpy() // (1440 * MINUTE_US)
    pairs = ((flow["buy_volume"] + flow["sell_volume"], candles["volume"]),
             (flow["buy_volume"], candles["taker_buy_volume"]))
    worst = 0.0
    for ours, theirs in pairs:
        ours, theirs = (pd.Series(np.asarray(values)).groupby(day).sum() for values in (ours, theirs))
        worst = max(worst, float(((ours - theirs).abs() / theirs).max()))
    return worst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--start", required=True, help="first month, YYYY-MM")
    parser.add_argument("--end", required=True, help="last month, YYYY-MM")
    parser.add_argument("--market", choices=sorted(MARKETS), default="um")
    parser.add_argument("--out", type=Path, default=data_root())
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--keep-raw", action="store_true", help="keep the archives, about 20 GB for three years")
    args = parser.parse_args()

    months = month_range(args.start, args.end)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(fetch_month, args.symbol, m, args.market, args.out, args.keep_raw) for m in months]
        for month, job in zip(months, jobs):
            flow = pd.read_parquet(job.result(), columns=["ts_us", "buy_volume", "sell_volume"])
            candles = args.out / args.symbol / "klines_1m" / f"{month}.parquet"
            note = "no candles to compare with"
            if candles.exists():
                worst = difference_from_candles(flow, pd.read_parquet(candles))
                note = f"largest daily difference from the candles {worst:.4%}"
            print(f"{month}: {len(flow)} minutes, {note}", flush=True)


if __name__ == "__main__":
    main()
