import hashlib
import io
import zipfile
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from common import download_daily as dd
from common import download_klines as dk

METRICS_HEADER = ("create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
                  "sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n")


def zipped(text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("day.csv", text)
    return buffer.getvalue()


def book_day(day: str, levels=(1, 2, 3, 4, 5), seconds=("00:00:08", "00:00:38")) -> bytes:
    rows = [f"{day} {second},{side * level},{level * 10 + (side > 0)},{(level * 10 + (side > 0)) * 100}"
            for second in seconds for side in (-1, 1) for level in levels]
    return zipped("timestamp,percentage,depth,notional\n" + "\n".join(rows) + "\n")


def metrics_day(day: str, times=("00:00:00", "00:05:00")) -> bytes:
    rows = [f"{day} {time},BTCUSDT,{100 + i},{(100 + i) * 50},1.5,1.4,,0.9" for i, time in enumerate(times)]
    return zipped(METRICS_HEADER + "\n".join(rows) + "\n")


def serve(monkeypatch, make_day, missing=(), digest=None, failures=0, without_checksum=()):
    """Serve one archive a day; the first ``failures`` requests break."""
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        if len(asked) <= failures:
            raise ConnectionResetError("broken")
        day = url.removesuffix(".CHECKSUM").removesuffix(".zip")[-10:]
        if day in missing or (day in without_checksum and url.endswith(".CHECKSUM")):
            raise HTTPError(url, 404, "Not Found", None, None)
        payload = make_day(day)
        if url.endswith(".CHECKSUM"):
            return io.BytesIO(f"{digest or hashlib.sha256(payload).hexdigest()}  file.zip\n".encode())
        return io.BytesIO(payload)

    monkeypatch.setattr(dk, "urlopen", urlopen)
    monkeypatch.setattr(dk, "RETRY_SECONDS", 0)
    return asked


def test_book_depth_gets_one_row_per_snapshot_with_bids_below_the_price():
    book = dd.parse_book_depth(book_day("2024-02-01"))

    second = pd.Timestamp("2024-02-01").value // 1000
    assert book["ts_us"].tolist() == [second + 8_000_000, second + 38_000_000]
    assert book.loc[0, ["bid_quantity_1", "ask_quantity_1", "bid_quantity_5", "ask_quantity_5"]].tolist() == [10, 11, 50, 51]
    assert book.loc[0, ["bid_usd_1", "ask_usd_5"]].tolist() == [1000, 5100]


def test_the_level_that_exists_only_since_2026_is_left_out():
    old, new = dd.parse_book_depth(book_day("2024-02-01")), dd.parse_book_depth(
        book_day("2024-02-01", levels=(0.2, 1, 2, 3, 4, 5)))

    pd.testing.assert_frame_equal(old, new)


def test_a_snapshot_without_all_levels_is_an_error():
    with pytest.raises(ValueError, match="levels"):
        dd.parse_book_depth(book_day("2024-02-01", levels=(1, 2, 3, 5)))


def test_metrics_are_put_in_order_of_time_and_keep_empty_values():
    metrics = dd.parse_metrics(metrics_day("2024-02-01", times=("00:10:00", "00:00:00", "00:05:00")))

    start = pd.Timestamp("2024-02-01").value // 1000
    assert (metrics["ts_us"] - start).tolist() == [0, 300_000_000, 600_000_000]
    assert metrics["open_interest"].tolist() == [101, 102, 100]
    assert metrics["open_interest_usd"].tolist() == [5050, 5100, 5000]
    assert metrics["accounts_ratio"].isna().all()
    assert metrics["top_positions_ratio"].tolist() == [1.4] * 3


@pytest.mark.parametrize("kind, make_day, folder, rows", [
    ("bookDepth", book_day, "book_depth", 58), ("metrics", metrics_day, "metrics", 58),
])
def test_the_days_of_a_month_become_one_file(tmp_path, monkeypatch, kind, make_day, folder, rows):
    asked = serve(monkeypatch, make_day)

    path = dd.fetch_month(kind, "BTCUSDT", "2024-02", tmp_path)

    assert path == tmp_path / "BTCUSDT" / folder / "2024-02.parquet"
    table = pq.read_table(path)
    assert table.num_rows == rows
    assert (np.diff(table["ts_us"].to_numpy()) > 0).all()
    assert table.schema.metadata[b"missing_days"] == b""
    assert len(asked) == 58
    assert dd.fetch_month(kind, "BTCUSDT", "2024-02", tmp_path) == path
    assert len(asked) == 58


def test_a_day_that_was_never_published_is_named_and_a_broken_connection_is_not_one(tmp_path, monkeypatch):
    serve(monkeypatch, metrics_day, missing={"2024-02-03"}, failures=2)

    table = pq.read_table(dd.fetch_month("metrics", "BTCUSDT", "2024-02", tmp_path))

    assert table.schema.metadata[b"missing_days"] == b"2024-02-03"
    assert table.num_rows == 56


def test_a_published_day_without_its_checksum_is_an_error_not_a_missing_day(tmp_path, monkeypatch):
    serve(monkeypatch, metrics_day, without_checksum={"2024-02-03"})

    with pytest.raises(ValueError, match="BTCUSDT-metrics-2024-02-03.zip has no published checksum"):
        dd.fetch_month("metrics", "BTCUSDT", "2024-02", tmp_path)
    assert not list(tmp_path.rglob("*.*"))


def test_a_month_is_not_saved_while_its_days_may_still_be_published(tmp_path, monkeypatch):
    today = pd.Timestamp.now("UTC").strftime("%Y-%m-%d")
    days = [str(day) for day in pd.period_range(f"{today[:7]}-01", periods=31, freq="D")]
    serve(monkeypatch, metrics_day, missing={day for day in days if day >= today})

    with pytest.raises(ValueError, match=f"{today} is not published yet"):
        dd.fetch_month("metrics", "BTCUSDT", today[:7], tmp_path)
    assert not list(tmp_path.rglob("*.*"))


def test_a_row_outside_its_day_is_an_error(tmp_path, monkeypatch):
    serve(monkeypatch, lambda day: metrics_day("2024-02-07"))

    with pytest.raises(ValueError, match="2024-02-01"):
        dd.fetch_month("metrics", "BTCUSDT", "2024-02", tmp_path)


def test_a_wrong_checksum_leaves_no_file(tmp_path, monkeypatch):
    serve(monkeypatch, metrics_day, digest="0" * 64)

    with pytest.raises(ValueError, match="checksum"):
        dd.fetch_month("metrics", "BTCUSDT", "2024-02", tmp_path)
    assert not list(tmp_path.rglob("*.*"))
