"""Turn raw snapshot/delta parquet files into a sampled feature time series.

The book is replayed update by update and sampled on a fixed time grid (by
``event_time``). Each sample is a flat feature vector plus the mid price.
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from orderbook_encoder.book.book import LocalBook

# {HH}_snapshot.parquet.zst[.N] and {HH}_delta.parquet.zst[.N]
_FILE_RE = re.compile(r"^(\d{2})_(snapshot|delta)\.parquet\.zst(?:\.\d+)?$")


def features_from_book(book: LocalBook, depth: int) -> tuple[np.ndarray, float] | None:
    """Build a feature vector from the current book state.

    Returns ``(vector, mid)`` where ``vector`` has shape ``(4 * depth,)`` and
    layout ``[bid_off x D, bid_qty x D, ask_off x D, ask_qty x D]`` with
    ``off = |price - mid| / mid`` and ``qty = log1p(qty)``. When fewer than
    ``depth`` levels exist on a side, the offset repeats the deepest available
    level and the quantity is zero (padding). Returns ``None`` if the book is
    invalid.
    """
    if not book.is_valid():
        return None
    mid = book.mid()
    if mid is None:
        return None

    bids, asks = book.top_levels(depth)

    bid_off, bid_qty = _side_features(bids, mid, depth)
    ask_off, ask_qty = _side_features(asks, mid, depth)

    vector = np.concatenate([bid_off, bid_qty, ask_off, ask_qty]).astype(np.float32)
    return vector, mid


def _side_features(
    levels: list[tuple[float, float]], mid: float, depth: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(offsets, log_qtys)`` of length ``depth`` for one side."""
    off = np.zeros(depth, dtype=np.float32)
    qty = np.zeros(depth, dtype=np.float32)
    last_off = 0.0
    for i in range(depth):
        if i < len(levels):
            price, q = levels[i]
            last_off = abs(price - mid) / mid
            off[i] = last_off
            qty[i] = np.log1p(q)
        else:
            # Padding: repeat the deepest offset, quantity stays zero.
            off[i] = last_off
            qty[i] = 0.0
    return off, qty


def _files(day_dir: Path, kind: str) -> dict[str, list[Path]]:
    """Files of one kind (``snapshot`` or ``delta``) by hour, reconnect rotations included."""
    hours: dict[str, list[Path]] = {}
    for path in sorted(day_dir.iterdir()):
        match = _FILE_RE.match(path.name)
        if match and match.group(2) == kind:
            hours.setdefault(match.group(1), []).append(path)
    return hours


def _load_snapshots(day_dir: Path) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Map the id of the last update a snapshot contains to its ``(prices, qtys, sides)``."""
    snapshots = {}
    for path in (path for paths in _files(day_dir, "snapshot").values() for path in paths):
        for last_id, levels in pd.read_parquet(path).groupby("last_update_id"):
            snapshots[int(last_id)] = _levels(levels)
    return snapshots


def _updates(day_dir: Path) -> Iterator[tuple[int, int, int, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Yield ``(event_time, first_id, last_id, (prices, qtys, sides))`` in replay order."""
    for _, paths in sorted(_files(day_dir, "delta").items()):
        rows = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
        rows = rows.sort_values(["event_time", "final_update_id"], kind="stable")
        event_time, first_id, last_id = (rows[name].to_numpy()
                                         for name in ("event_time", "first_update_id", "final_update_id"))
        prices, qtys, sides = _levels(rows)
        # One update is several rows with the same id.
        starts = np.flatnonzero(np.diff(last_id, prepend=last_id[:1] - 1))
        for start, end in zip(starts, np.append(starts[1:], len(rows))):
            yield (int(event_time[start]), int(first_id[start]), int(last_id[start]),
                   (prices[start:end], qtys[start:end], sides[start:end]))


def _levels(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return rows["price"].to_numpy(), rows["qty"].to_numpy(), rows["side"].astype(str).to_numpy()


def sample_day(day_dir: Path, depth: int, interval_sec: float) -> dict | None:
    """Replay a full day and sample features on a fixed time grid.

    The exchange numbers its updates one by one, so the ids decide what the book
    is. A snapshot is loaded right before the update that follows it, never at
    the start of its hour: the collector may take it in the middle. When an id
    is missing, the book is unknown and there are no samples until the next
    snapshot. A pause without a missing id is a quiet market and is sampled.
    This fits feeds with contiguous ids (checked on Bybit). Binance futures link
    updates through ``pu`` instead and are not supported.

    A sample at a multiple of ``interval_sec`` holds the book before the first
    update at or after that time. Samples of an invalid book are skipped.

    Returns ``{'ts_us': int64 (T,), 'features': float32 (T, 4*depth),
    'mid': float64 (T,)}`` or ``None`` when the day has no valid samples.
    """
    day_dir = Path(day_dir)
    if not day_dir.exists():
        return None

    snapshots = _load_snapshots(day_dir)
    interval_ms = int(round(interval_sec * 1000))

    book = LocalBook()
    book_id: int | None = None  # last update in the book, None while the book is unknown
    next_tick = 0
    ts_out: list[int] = []
    feat_out: list[np.ndarray] = []
    mid_out: list[float] = []

    for event_time, first_id, last_id, levels in _updates(day_dir):
        if first_id - 1 in snapshots:
            if book_id != first_id - 1:
                next_tick = -(-event_time // interval_ms) * interval_ms
            book.apply_snapshot(*snapshots[first_id - 1])
            book_id = first_id - 1
        if book_id is not None and first_id != book_id + 1:
            book_id = None
        if book_id is None:
            continue

        while next_tick <= event_time:
            out = features_from_book(book, depth)
            if out is not None:
                vector, mid = out
                ts_out.append(next_tick * 1000)
                feat_out.append(vector)
                mid_out.append(mid)
            next_tick += interval_ms
        book.apply_delta(*levels)
        book_id = last_id

    if not ts_out:
        return None

    return {
        "ts_us": np.asarray(ts_out, dtype=np.int64),
        "features": np.stack(feat_out).astype(np.float32),
        "mid": np.asarray(mid_out, dtype=np.float64),
    }
