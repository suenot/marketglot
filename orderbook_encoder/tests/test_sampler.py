import numpy as np
import pandas as pd
import pytest

from orderbook_encoder.book.book import LocalBook
from orderbook_encoder.book.sampler import features_from_book, sample_day


# -- features_from_book ----------------------------------------------------


def test_features_shape_and_layout():
    book = LocalBook()
    book.apply_snapshot(
        prices=[100.0, 99.0, 101.0, 102.0],
        qtys=[1.0, 2.0, 3.0, 4.0],
        sides=["bid", "bid", "ask", "ask"],
    )
    depth = 2
    out = features_from_book(book, depth)
    assert out is not None
    vec, mid = out
    assert vec.shape == (4 * depth,)
    assert vec.dtype == np.float32
    assert mid == pytest.approx(100.5)

    bid_off = vec[0:depth]
    bid_qty = vec[depth : 2 * depth]
    ask_off = vec[2 * depth : 3 * depth]
    ask_qty = vec[3 * depth : 4 * depth]

    assert bid_off[0] == pytest.approx(abs(100.0 - mid) / mid)
    assert bid_off[1] == pytest.approx(abs(99.0 - mid) / mid)
    assert bid_qty[0] == pytest.approx(np.log1p(1.0))
    assert bid_qty[1] == pytest.approx(np.log1p(2.0))
    assert ask_off[0] == pytest.approx(abs(101.0 - mid) / mid)
    assert ask_off[1] == pytest.approx(abs(102.0 - mid) / mid)
    assert ask_qty[0] == pytest.approx(np.log1p(3.0))
    assert ask_qty[1] == pytest.approx(np.log1p(4.0))


def test_features_padding_repeats_deepest_offset_zero_qty():
    book = LocalBook()
    # Only one level per side, depth 3 -> two padded slots per side.
    book.apply_snapshot(
        prices=[100.0, 101.0],
        qtys=[1.0, 2.0],
        sides=["bid", "ask"],
    )
    depth = 3
    vec, mid = features_from_book(book, depth)
    bid_off = vec[0:depth]
    bid_qty = vec[depth : 2 * depth]
    deepest = abs(100.0 - mid) / mid
    assert bid_off[0] == pytest.approx(deepest)
    # Padded offsets repeat the deepest available level.
    assert bid_off[1] == pytest.approx(deepest)
    assert bid_off[2] == pytest.approx(deepest)
    # Padded quantities are zero.
    assert bid_qty[1] == 0.0
    assert bid_qty[2] == 0.0


def test_features_invalid_book_returns_none():
    book = LocalBook()
    book.apply_snapshot(prices=[100.0], qtys=[1.0], sides=["bid"])
    assert features_from_book(book, depth=2) is None


# -- sample_day ------------------------------------------------------------


def _write_snapshot(day_dir, hour, prices, qtys, sides, last_id=0, rotation=None):
    """The book after update ``last_id``; the first delta on top of it has the next id."""
    df = pd.DataFrame(
        {
            "ts": np.zeros(len(prices), dtype=np.int64),
            "last_update_id": np.full(len(prices), last_id, dtype=np.int64),
            "side": pd.Series(sides, dtype="category"),
            "price": np.asarray(prices, dtype=np.float64),
            "qty": np.asarray(qtys, dtype=np.float64),
        }
    )
    _write(df, day_dir, f"{hour}_snapshot", rotation)


def _write_delta(day_dir, hour, rows, first_id=1, rotation=None):
    """rows: list of (event_time, side, price, qty), one update each, numbered from ``first_id``."""
    event_time = np.array([r[0] for r in rows], dtype=np.int64)
    ids = first_id + np.arange(len(rows), dtype=np.int64)
    df = pd.DataFrame(
        {
            "event_time": event_time,
            "recv_time": event_time + 1,
            "first_update_id": ids,
            "final_update_id": ids,
            "side": pd.Series([r[1] for r in rows], dtype="category"),
            "price": np.array([r[2] for r in rows], dtype=np.float64),
            "qty": np.array([r[3] for r in rows], dtype=np.float64),
        }
    )
    _write(df, day_dir, f"{hour}_delta", rotation)


def _write(df, day_dir, stem, rotation):
    day_dir.mkdir(exist_ok=True)
    suffix = "" if rotation is None else f".{rotation}"
    df.to_parquet(day_dir / f"{stem}.parquet.zst{suffix}", compression="zstd")


HOUR_MS = 3_600_000
SIDES = ["bid", "ask"]


def _seconds(out):
    return [int(ts) // 1_000_000 for ts in out["ts_us"]]


def test_sample_day_missing_dir_returns_none(tmp_path):
    assert sample_day(tmp_path / "nope", depth=2, interval_sec=1.0) is None


def test_sample_day_no_valid_returns_none(tmp_path):
    day = tmp_path / "day"
    # One-sided book is never valid -> no samples.
    _write_snapshot(day, "00", [100.0], [1.0], ["bid"])
    _write_delta(day, "00", [(1000, "bid", 99.0, 1.0)])
    assert sample_day(day, depth=2, interval_sec=1.0) is None


def test_sample_day_basic_grid_and_values(tmp_path):
    day = tmp_path / "day"
    _write_snapshot(day, "00", prices=[100.0, 101.0], qtys=[1.0, 1.0], sides=SIDES)
    # Deltas at t=0ms, 500ms, 1000ms. interval 1s -> grid ticks at 0 and 1000.
    _write_delta(day, "00", rows=[
        (0, "bid", 100.0, 2.0),
        (500, "ask", 101.0, 3.0),
        (1000, "bid", 100.0, 4.0),
    ])
    out = sample_day(day, depth=2, interval_sec=1.0)
    assert out["ts_us"].tolist() == [0, 1_000_000]
    assert out["features"].shape == (2, 8)
    assert out["mid"].tolist() == [100.5, 100.5]

    # At tick 0 the book is the raw snapshot (bid qty 1.0, before delta applied).
    assert out["features"][0][2] == pytest.approx(np.log1p(1.0))
    # At tick 1000 the first two deltas have been applied (bid qty 2.0, ask 3.0).
    assert out["features"][1][2] == pytest.approx(np.log1p(2.0))
    assert out["features"][1][6] == pytest.approx(np.log1p(3.0))


def test_sample_day_ticks_are_whole_intervals(tmp_path):
    day = tmp_path / "day"
    _write_snapshot(day, "00", [100.0, 101.0], [1.0, 1.0], SIDES)
    _write_delta(day, "00", [(300, "bid", 100.0, 2.0), (2100, "bid", 100.0, 3.0)])
    assert _seconds(sample_day(day, depth=2, interval_sec=1.0)) == [1, 2]


def test_sample_day_delta_rotation_merged(tmp_path):
    day = tmp_path / "day"
    _write_snapshot(day, "00", prices=[100.0, 101.0], qtys=[1.0, 1.0], sides=SIDES)
    # The rotated file starts with the rest of the update the first file ends with.
    _write_delta(day, "00", rows=[(0, "bid", 100.0, 2.0), (1000, "bid", 100.0, 9.0)])
    _write_delta(day, "00", rows=[(1000, "ask", 101.0, 5.0), (2000, "ask", 101.0, 6.0)], first_id=2, rotation=1)
    out = sample_day(day, depth=2, interval_sec=1.0)
    assert _seconds(out) == [0, 1, 2]
    # The sample at 1000 is taken before the update of 1000, the one at 2000 after all of it.
    assert out["features"][1][[2, 6]] == pytest.approx(np.log1p([2.0, 1.0]))
    assert out["features"][2][[2, 6]] == pytest.approx(np.log1p([9.0, 5.0]))


def test_sample_day_qty_zero_removes_level(tmp_path):
    day = tmp_path / "day"
    _write_snapshot(day, "00", prices=[100.0, 99.0, 101.0], qtys=[1.0, 1.0, 1.0], sides=["bid", "bid", "ask"])
    # Remove best bid 100.0 at t=0, then sample at tick 1000.
    _write_delta(day, "00", rows=[(0, "bid", 100.0, 0.0), (1000, "ask", 101.0, 2.0)])
    # Tick 0 still sees the full snapshot, tick 1000 has best bid 99.0.
    assert sample_day(day, depth=2, interval_sec=1.0)["mid"].tolist() == [100.5, 100.0]


def test_a_snapshot_is_not_used_before_it_was_taken(tmp_path):
    """The collector takes the snapshot of an hour in the middle of it, for example at 13:30."""
    day = tmp_path / "day"
    _write_delta(day, "00", [(s * 1000, "bid", 100.0, 1.0 + s) for s in range(6)])
    _write_snapshot(day, "00", [200.0, 201.0], [1.0, 1.0], SIDES, last_id=3)
    out = sample_day(day, depth=2, interval_sec=1.0)
    assert _seconds(out) == [3, 4, 5]
    assert out["mid"].tolist() == [200.5, 200.5, 200.5]


def test_updates_already_in_the_snapshot_are_skipped(tmp_path):
    day = tmp_path / "day"
    _write_delta(day, "00", [(0, "bid", 100.5, 1.0), (1000, "bid", 99.0, 1.0), (2000, "bid", 99.0, 2.0)])
    _write_snapshot(day, "00", [100.0, 101.0], [1.0, 1.0], SIDES, last_id=1)
    assert sample_day(day, depth=2, interval_sec=1.0)["mid"].tolist() == [100.5, 100.5]


def test_no_samples_from_a_lost_update_to_the_next_snapshot(tmp_path):
    day = tmp_path / "day"
    _write_snapshot(day, "00", [100.0, 101.0], [1.0, 1.0], SIDES)
    _write_delta(day, "00", [(0, "bid", 100.0, 2.0), (1000, "bid", 100.0, 3.0)])
    # Updates 3 to 9 were lost while the collector was reconnecting.
    _write_delta(day, "00", [(5000, "bid", 100.0, 4.0), (6000, "bid", 100.0, 5.0),
                             (7000, "bid", 100.0, 6.0), (8000, "bid", 100.0, 7.0)], first_id=10, rotation=1)
    _write_snapshot(day, "00", [300.0, 301.0], [1.0, 1.0], SIDES, last_id=11, rotation=1)
    out = sample_day(day, depth=2, interval_sec=1.0)
    assert _seconds(out) == [0, 1, 7, 8]
    assert out["mid"].tolist() == [100.5, 100.5, 300.5, 300.5]


def test_a_quiet_market_is_still_sampled(tmp_path):
    """No lost update means the book did not change, however long the pause was."""
    day = tmp_path / "day"
    _write_snapshot(day, "00", [100.0, 101.0], [1.0, 1.0], SIDES)
    _write_delta(day, "00", [(0, "bid", 100.0, 2.0), (4000, "bid", 100.0, 3.0)])
    assert _seconds(sample_day(day, depth=2, interval_sec=1.0)) == [0, 1, 2, 3, 4]


def test_no_samples_inside_a_hole_that_ends_with_a_snapshot(tmp_path):
    """The usual reconnect: the new snapshot is one update older than the first new delta."""
    day = tmp_path / "day"
    _write_snapshot(day, "00", [100.0, 101.0], [1.0, 1.0], SIDES)
    _write_delta(day, "00", [(0, "bid", 100.0, 2.0)])
    _write_delta(day, "00", [(5000, "bid", 300.0, 4.0), (6000, "bid", 300.0, 5.0)], first_id=10, rotation=1)
    _write_snapshot(day, "00", [300.0, 301.0], [1.0, 1.0], SIDES, last_id=9, rotation=1)
    assert _seconds(sample_day(day, depth=2, interval_sec=1.0)) == [0, 5, 6]


@pytest.mark.parametrize("first_id, expected", [(2, [0, 3600]), (50, [0])])
def test_the_book_goes_into_the_next_hour_only_without_a_loss(tmp_path, first_id, expected):
    day = tmp_path / "day"
    _write_snapshot(day, "00", [100.0, 101.0], [1.0, 1.0], SIDES)
    _write_delta(day, "00", [(0, "bid", 100.0, 2.0)])
    _write_delta(day, "01", [(HOUR_MS, "bid", 100.0, 3.0)], first_id=first_id)
    out = sample_day(day, depth=2, interval_sec=3600.0)
    assert _seconds(out) == expected


def test_a_restart_of_the_numbering_needs_a_new_snapshot(tmp_path):
    day = tmp_path / "day"
    _write_snapshot(day, "00", [100.0, 101.0], [1.0, 1.0], SIDES, last_id=999)
    _write_delta(day, "00", [(0, "bid", 100.0, 2.0)], first_id=1000)
    _write_delta(day, "00", [(1000, "bid", 100.0, 3.0), (2000, "bid", 100.0, 4.0), (3000, "bid", 100.0, 5.0)],
                 first_id=1, rotation=1)
    _write_snapshot(day, "00", [300.0, 301.0], [1.0, 1.0], SIDES, last_id=2, rotation=1)
    out = sample_day(day, depth=2, interval_sec=1.0)
    assert _seconds(out) == [0, 3]
    assert out["mid"].tolist() == [100.5, 300.5]
