import hashlib
import io
import zipfile

import numpy as np
import pyarrow.parquet as pq
import pytest

from common import download_klines as dk

HEADER = "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"


def make_zip(open_times, header=True):
    rows = "".join(f"{t},100,101,99,100.5,2,{t + 59_999},201,7,1,100.5,0\n" for t in open_times)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("candles.csv", (HEADER if header else "") + rows)
    return buffer.getvalue()


def serve(monkeypatch, payload, digest):
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        return io.BytesIO(f"{digest}  file.zip\n".encode() if url.endswith(".CHECKSUM") else payload)

    monkeypatch.setattr(dk, "urlopen", urlopen)
    return calls


def test_month_range_includes_both_ends():
    assert dk.month_range("2024-11", "2025-02") == ["2024-11", "2024-12", "2025-01", "2025-02"]


@pytest.mark.parametrize("header", [True, False])
def test_milliseconds_and_microseconds_give_the_same_time(header):
    ms = [1_700_000_040_000, 1_700_000_100_000]
    from_ms = dk.parse_archive(make_zip(ms, header))
    from_us = dk.parse_archive(make_zip([t * 1000 for t in ms], header))
    assert from_ms["ts_us"].to_pylist() == [t * 1000 for t in ms] == from_us["ts_us"].to_pylist()
    assert from_ms["timestamp"].to_pylist() == [1_700_000_040, 1_700_000_100]


def test_unordered_candles_are_rejected():
    with pytest.raises(ValueError, match="ordered"):
        dk.parse_archive(make_zip([1_700_000_100_000, 1_700_000_040_000]))


def test_month_is_saved_once_with_its_source(tmp_path, monkeypatch):
    payload = make_zip([1_700_000_040_000])
    calls = serve(monkeypatch, payload, hashlib.sha256(payload).hexdigest())
    path = dk.fetch_month("BTCUSDT", "2023-11", "um", tmp_path)
    assert path == tmp_path / "BTCUSDT" / "klines_1m" / "2023-11.parquet"
    table = pq.read_table(path)
    np.testing.assert_allclose(table["close"].to_numpy(), [100.5])
    assert table.schema.metadata[b"market"] == b"um"
    assert dk.fetch_month("BTCUSDT", "2023-11", "um", tmp_path) == path
    assert len(calls) == 2


def test_wrong_checksum_leaves_no_file(tmp_path, monkeypatch):
    serve(monkeypatch, make_zip([1_700_000_040_000]), "0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        dk.fetch_month("BTCUSDT", "2023-11", "um", tmp_path)
    assert not list(tmp_path.rglob("*.parquet"))
