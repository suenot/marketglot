"""Turn the public order book archive of Bybit into one row per second.

The archive holds every update of the USDT perpetual book: 500 levels a side, 200 since August
2025, an update about every 100 ms, 0.1 to 0.9 GB of zip a day. A day is downloaded, replayed and
saved as <out>/<SYMBOL>/book_1s/YYYY-MM-DD.parquet (about 10 MB), then the archive is deleted.

    python -m common.download_orderbook --start 2023-03-01 --end 2026-02-28 --every 12

A row describes the book at the end of its second and what happened during it: ``updates``,
``order_flow`` (order flow imbalance at the best price: Cont, Kukanov, Stoikov, 2014) and the
orders added and removed within 2 bps of the price. Quantities are in coins. The state is empty
where it is not known: before the first snapshot, after a lost update until the next snapshot,
when the book is silent for more than five seconds, and when the best bid is not below the best ask.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import zipfile
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from common.config import data_root

BASE_URL = "https://quote-saver.bycsi.com/orderbook/linear"
DEPTHS = (500, 200)  # levels in the archive: the older files first
ATTEMPTS = 50  # in a row without a single new byte
RETRY_SECONDS = 5
CHUNK = 1 << 20

SECONDS = 86_400
LEVELS = 10
DISTANCES_BPS = (0.5, 1, 2, 3, 5, 8)
NEAR = 2e-4  # added and removed orders are counted up to this distance from the middle
MAX_AGE_MS = 5_000
SIDES = ("bid", "ask")
STATE = [
    *(f"{side}_{value}_{level}" for side in SIDES for value in ("price", "quantity") for level in range(1, LEVELS + 1)),
    *(f"{side}_depth_{distance}" for side in SIDES for distance in DISTANCES_BPS),
    *(f"{side}_reach" for side in SIDES),
]
FLOW = ["updates", "order_flow", "bid_added", "bid_removed", "ask_added", "ask_removed"]


def describe_side(levels: dict[float, float], middle: float, sign: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Ten best levels, the quantity within each distance, and how far the side reaches in bps."""
    prices = np.fromiter(levels.keys(), float, len(levels))
    order = np.argsort(sign * prices)
    prices, quantities = prices[order], np.fromiter(levels.values(), float, len(levels))[order]
    best = np.full((2, LEVELS), np.nan)
    count = min(LEVELS, len(prices))
    best[0, :count], best[1, :count] = prices[:count], quantities[:count]
    distance = np.round(sign * (prices / middle - 1) * 1e4, 6)
    within = np.r_[0.0, np.cumsum(quantities)][np.searchsorted(distance, DISTANCES_BPS, side="right")]
    return best.ravel(), np.where(distance[-1] >= DISTANCES_BPS, within, np.nan), distance[-1]


def describe(bids: dict[float, float], asks: dict[float, float]) -> np.ndarray:
    middle = (max(bids) + min(asks)) / 2
    best_bids, bid_depth, bid_reach = describe_side(bids, middle, -1)
    best_asks, ask_depth, ask_reach = describe_side(asks, middle, 1)
    return np.concatenate([best_bids, best_asks, bid_depth, ask_depth, [bid_reach, ask_reach]])


def apply(levels: dict[float, float], rows: list, first: float, last: float) -> tuple[float, float]:
    """Write new quantities into one side; what was added and removed between two prices."""
    added = removed = 0.0
    for price, quantity in rows:
        price, quantity = float(price), float(quantity)
        change = quantity - levels.get(price, 0.0)
        if quantity:
            levels[price] = quantity
        else:
            levels.pop(price, None)
        if first <= price <= last:
            if change > 0:
                added += change
            else:
                removed -= change
    return added, removed


def top_of(bids: dict[float, float], asks: dict[float, float]) -> tuple[float, float, float, float] | None:
    """Best bid, its quantity, best ask, its quantity; None when this is not a valid book."""
    if not bids or not asks:
        return None
    bid, ask = max(bids), min(asks)
    return (bid, bids[bid], ask, asks[ask]) if bid < ask else None


def flow_between(old: tuple, new: tuple) -> float:
    """Order flow imbalance of one update: positive when buyers got stronger at the best price."""
    old_bid, old_bids, old_ask, old_asks = old
    bid, bids, ask, asks = new
    return ((bids if bid >= old_bid else 0.0) - (old_bids if bid <= old_bid else 0.0)
            - (asks if ask <= old_ask else 0.0) + (old_asks if ask >= old_ask else 0.0))


def book_seconds(messages: Iterable[dict], day: str) -> pd.DataFrame:
    """Replay the messages of a day into 86,400 rows."""
    start = pd.Timestamp(day).value // 10**6
    state, flow = np.full((SECONDS, len(STATE)), np.nan), np.zeros((SECONDS, len(FLOW)))
    bids: dict[float, float] = {}
    asks: dict[float, float] = {}
    top = last_update = None
    second = last_ms = 0

    def close_seconds(until: int) -> None:
        """Rows of the seconds that end before ``until``, while the book is not too old."""
        fresh = min(until, (last_ms + MAX_AGE_MS) // 1000)
        if top is not None and fresh > second:
            state[second:fresh] = describe(bids, asks)

    for message in messages:
        now = message["ts"] - start
        if now >= SECONDS * 1000:
            break
        if now // 1000 > second:
            close_seconds(now // 1000)
            second = now // 1000
        last_ms = max(now, 0)
        data, before = message["data"], top
        flow[second, 0] += 1
        if message["type"] == "snapshot":
            bids, asks = ({float(price): float(quantity) for price, quantity in data[side]} for side in "ba")
            before = None
        elif last_update is None or data["u"] != last_update + 1:
            bids, asks, top, last_update = {}, {}, None, None
            continue
        else:
            middle = (before[0] + before[2]) / 2 if before else np.nan
            changed = (*apply(bids, data["b"], middle * (1 - NEAR), np.inf),
                       *apply(asks, data["a"], 0.0, middle * (1 + NEAR)))
        last_update, top = data["u"], top_of(bids, asks)
        if before and top:
            flow[second, 1:] += (flow_between(before, top), *changed)
    close_seconds(SECONDS)

    table = {"ts_us": (start + np.arange(SECONDS) * 1000) * 1000}
    for names, values in ((STATE, state), (FLOW, flow)):
        for name, column in zip(names, values.T):
            table[name] = column if "price" in name else column.astype(np.float32)
    return pd.DataFrame(table)


def read_messages(path: Path) -> Iterator[dict]:
    """The lines of an archive; reading to the end also checks its CRC."""
    with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as lines:
        for line in lines:
            if line.strip():
                yield json.loads(line)


def download(url: str, target: Path) -> None:
    """Save a large file; after a broken connection go on where it stopped."""
    failures, size = 0, None
    with open(target, "wb") as file:
        while failures < ATTEMPTS:
            have = file.tell()
            request = Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            try:
                with urlopen(request, timeout=60) as response:
                    if response.status != 206:
                        file.seek(0)
                        file.truncate()
                    size = file.tell() + int(response.headers["Content-Length"])
                    while chunk := response.read(CHUNK):
                        file.write(chunk)
            except HTTPError as error:
                if error.code < 500:
                    raise
            except (OSError, HTTPException):
                pass
            if file.tell() == size:
                return
            failures = 0 if file.tell() > have else failures + 1
            time.sleep(RETRY_SECONDS)
    raise OSError(f"could not download {url}")


def fetch_day(symbol: str, day: str, out_dir: Path) -> Path:
    target = out_dir / symbol / "book_1s" / f"{day}.parquet"
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    raw, partial = target.with_suffix(".zip.part"), target.with_suffix(".part")
    try:
        for depth in DEPTHS:
            url = f"{BASE_URL}/{symbol}/{day}_{symbol}_ob{depth}.data.zip"
            try:
                download(url, raw)
                break
            except HTTPError as error:
                if error.code not in (403, 404):
                    raise
        else:
            raise FileNotFoundError(f"the archive has no order book of {symbol} for {day}")
        with open(raw, "rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        messages = read_messages(raw)
        table = pa.Table.from_pandas(book_seconds(messages, day), preserve_index=False)
        for _ in messages:  # what is left after midnight, so that the CRC is checked
            pass
        pq.write_table(table.replace_schema_metadata({"source": url, "sha256": digest}), partial, compression="zstd")
        partial.replace(target)
    finally:
        raw.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
    return target


def sampled_days(first: str, last: str, every: int) -> list[str]:
    return [str(day.date()) for day in pd.date_range(first, last, freq=f"{every}D")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="last day, YYYY-MM-DD")
    parser.add_argument("--every", type=int, default=1, help="take every n-th day (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=data_root())
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    days = sampled_days(args.start, args.end, args.every)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(fetch_day, args.symbol, day, args.out) for day in days]
        for day, job in zip(days, jobs):
            known = pd.read_parquet(job.result(), columns=["bid_price_1"])["bid_price_1"].notna().sum()
            note = "" if known >= SECONDS - 60 else f"  {SECONDS - known} seconds without a book"
            print(f"{day}: {known} seconds{note}", flush=True)


if __name__ == "__main__":
    main()
