import hashlib
import io
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from common import download_flow as df

HEADER = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
JANUARY = pd.Timestamp("2024-01-01").value // 1_000_000  # milliseconds
MINUTE = 60_000


def trades(rows) -> pd.DataFrame:
    """(milliseconds from the start of 2024, price, quantity, seller is the taker)"""
    return pd.DataFrame(rows, columns=["ms", "price", "quantity", "sell"])


def random_trades(minutes: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = minutes * 40
    ms = np.sort(rng.integers(0, minutes * MINUTE, n))
    ms = ms[(ms // MINUTE) % 50 != 7]  # some minutes have no trades at all
    n = len(ms)
    price = np.round(40_000 * np.exp(np.cumsum(rng.standard_normal(n) * 1e-4)), 1)
    return pd.DataFrame({"ms": ms, "price": price, "quantity": np.round(np.exp(rng.normal(-3, 2.5, n)), 3) + 0.001,
                         "sell": rng.random(n) < 0.5})


def write_zip(path, data: pd.DataFrame, header: bool = True, scale: int = 1):
    rows = "".join(f"{i},{t.price},{t.quantity},{i},{i},{(JANUARY + t.ms) * scale},{str(bool(t.sell)).lower()}\n"
                   for i, t in enumerate(data.itertuples()))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("trades.csv", (HEADER if header else "") + rows)
    return path


def month_of(tmp_path, data, **options) -> pd.DataFrame:
    return df.read_month(write_zip(tmp_path / "trades.zip", data, **options))


def test_a_month_has_every_minute_even_without_trades(tmp_path):
    flow = month_of(tmp_path, trades([(5 * MINUTE, 100.0, 1.0, False), (9 * MINUTE, 101.0, 2.0, True)]))

    assert len(flow) == 31 * 1440
    assert flow["ts_us"].iloc[0] == JANUARY * 1000 and (np.diff(flow["ts_us"]) == 60_000_000).all()
    assert flow["buy_volume"].sum() == 1.0 and flow["sell_volume"].sum() == 2.0
    empty = flow.iloc[7]
    assert empty.drop(["ts_us", "poc"]).eq(0).all()
    assert empty["poc"] == flow["poc"].iloc[5]  # the last known level
    assert flow["poc"].notna().all()


def test_volume_is_split_by_side_and_by_trade_size_in_dollars(tmp_path):
    first = month_of(tmp_path, trades([
        (0, 100.0, 1.0, False), (1, 100.0, 20.0, False), (2, 100.0, 200.0, True),
        (3, 100.0, 2_000.0, False), (4, 100.0, 20_000.0, True), (5, 100.0, 3.0, False),
    ])).iloc[0]

    assert [first[f"usd_buy_{i}"] for i in range(5)] == [400, 2_000, 0, 200_000, 0]
    assert [first[f"usd_sell_{i}"] for i in range(5)] == [0, 0, 20_000, 0, 2_000_000]
    assert (first["buy_trades"], first["sell_trades"]) == (4, 2)


def test_late_flow_counts_only_the_last_ten_seconds(tmp_path):
    first = month_of(tmp_path, trades([
        (49_999, 100.0, 1.0, False), (50_000, 100.0, 2.0, False), (59_999, 100.0, 4.0, True), (60_000, 100.0, 8.0, True),
    ])).iloc[0]

    assert (first["usd_buy_late"], first["usd_sell_late"]) == (200, 400)


def test_footprint_numbers_of_one_minute(tmp_path):
    first = month_of(tmp_path, trades([
        (0, 100.00, 1.0, True), (1, 100.00, 5.0, False),    # low: mostly bought
        (2, 100.05, 30.0, True), (3, 100.05, 20.0, False),  # middle: most volume, balanced
        (4, 100.10, 1.0, False), (5, 100.10, 9.0, True),    # high: mostly sold
        (6, 100.02, 2.0, False),                            # only bought
    ])).iloc[0]

    assert first["poc"] == pytest.approx(100.05, rel=1e-4)
    assert (first["usd_buy_high"], first["usd_sell_high"]) == pytest.approx((100.1, 900.9))
    assert (first["usd_buy_low"], first["usd_sell_low"]) == pytest.approx((500 + 200.04, 100))
    assert first["imbalance_levels"] == 1  # two levels are bought, one is sold


def test_variance_uses_the_last_price_of_each_step_and_carries_it_over(tmp_path):
    flow = month_of(tmp_path, trades([
        (500, 100.0, 1.0, False), (900, 101.0, 1.0, False),  # second 0 ends at 101
        (12_000, 102.0, 1.0, True),                          # second 12, step 1
        (13_000, 101.0, 1.0, True),                          # second 13, step 1 ends at 101
        (3 * MINUTE, 103.0, 1.0, False),                     # after two empty minutes
    ]))
    up, down = np.log(102 / 101), np.log(101 / 102)

    # the first price of the month opens the first second
    assert flow["rv_1s"].iloc[0] == pytest.approx(np.log(101 / 100) ** 2 + up**2 + down**2)
    assert flow["rv_10s"].iloc[0] == pytest.approx(np.log(101 / 100) ** 2)
    assert flow["rv_1s"].iloc[3] == flow["rv_10s"].iloc[3] == pytest.approx(np.log(103 / 101) ** 2)
    signed = np.array([201.0, -102.0, -101.0])
    assert flow["flow_squared"].iloc[0] == pytest.approx((signed**2).sum())
    assert flow["flow_return"].iloc[0] == pytest.approx((signed * [np.log(101 / 100), up, down]).sum())


@pytest.mark.parametrize("header, scale", [(True, 1), (False, 1000)])
def test_reading_in_small_blocks_changes_nothing(tmp_path, header, scale):
    data = random_trades()
    path = write_zip(tmp_path / "trades.zip", data, header, scale)

    whole, blocks = df.read_month(path), df.read_month(path, block_size=5_000)

    pd.testing.assert_frame_equal(whole, blocks)
    minute = data["ms"] // MINUTE
    bought = data["quantity"].where(~data["sell"], 0).groupby(minute).sum()
    np.testing.assert_allclose(whole["buy_volume"].iloc[:300], bought.reindex(range(300), fill_value=0))
    usd = [column for column in whole if column.startswith("usd_") and column[-1].isdigit()]
    assert whole[usd].to_numpy().sum() == pytest.approx((data["price"] * data["quantity"]).sum())


def test_trades_out_of_order_or_from_another_month_are_errors(tmp_path):
    with pytest.raises(ValueError, match="ordered"):
        month_of(tmp_path, trades([(5_000, 100.0, 1.0, False), (4_000, 100.0, 1.0, False)]))
    with pytest.raises(ValueError, match="month"):
        month_of(tmp_path, trades([(0, 100.0, 1.0, False), (32 * 1440 * MINUTE, 100.0, 1.0, False)]))


class Response(io.BytesIO):
    def __init__(self, body: bytes, length: int | None = None):
        super().__init__(body)
        self.headers = {"Content-Length": str(len(body) if length is None else length)}


def serve(monkeypatch, payload: bytes, digest: str, cut: int | None = None):
    """Serve the archive; with ``cut`` the first connection breaks after that many bytes."""
    asked = []

    def urlopen(request, timeout):
        url = request if isinstance(request, str) else request.full_url
        if url.endswith(".CHECKSUM"):
            return Response(f"{digest}  file.zip\n".encode())
        start = int(request.get_header("Range").removeprefix("bytes=").rstrip("-"))
        asked.append(start)
        body = payload[start:]
        return Response(body[:cut], len(body)) if cut and len(asked) == 1 else Response(body)

    monkeypatch.setattr(df, "urlopen", urlopen)
    monkeypatch.setattr(df, "RETRY_SECONDS", 0)
    return asked


def test_a_broken_download_continues_and_the_archive_is_removed(tmp_path, monkeypatch):
    payload = write_zip(tmp_path / "source.zip", random_trades()).read_bytes()
    asked = serve(monkeypatch, payload, hashlib.sha256(payload).hexdigest(), cut=1_000)

    path = df.fetch_month("BTCUSDT", "2024-01", "um", tmp_path)

    assert asked == [0, 1_000]
    assert path == tmp_path / "BTCUSDT" / "flow_1m" / "2024-01.parquet"
    assert pq.read_table(path).num_rows == 31 * 1440
    assert pq.read_schema(path).metadata[b"market"] == b"um"
    assert not list((tmp_path / "BTCUSDT").rglob("*.zip*"))
    assert df.fetch_month("BTCUSDT", "2024-01", "um", tmp_path) == path
    assert len(asked) == 2


def test_the_archive_can_be_kept_and_is_not_downloaded_again(tmp_path, monkeypatch):
    payload = write_zip(tmp_path / "source.zip", random_trades()).read_bytes()
    asked = serve(monkeypatch, payload, hashlib.sha256(payload).hexdigest())

    df.fetch_month("BTCUSDT", "2024-01", "um", tmp_path, keep_raw=True).unlink()
    df.fetch_month("BTCUSDT", "2024-01", "um", tmp_path, keep_raw=True)

    assert asked == [0]
    assert (tmp_path / "BTCUSDT" / "aggTrades" / "BTCUSDT-aggTrades-2024-01.zip").exists()


def test_a_wrong_checksum_leaves_no_file(tmp_path, monkeypatch):
    payload = write_zip(tmp_path / "source.zip", random_trades()).read_bytes()
    serve(monkeypatch, payload, "0" * 64)

    with pytest.raises(ValueError, match="checksum"):
        df.fetch_month("BTCUSDT", "2024-01", "um", tmp_path)
    assert not list((tmp_path / "BTCUSDT").rglob("*.*"))


def test_difference_from_candles_is_the_worst_day():
    flow = pd.DataFrame({"ts_us": np.arange(2880) * 60_000_000, "buy_volume": 1.0, "sell_volume": 1.0})
    candles = pd.DataFrame({"ts_us": flow["ts_us"], "volume": 2.0, "taker_buy_volume": 1.0})
    assert df.difference_from_candles(flow, candles) == 0
    flow.loc[5, "buy_volume"] += 28.8  # one percent of the first day
    assert df.difference_from_candles(flow, candles) == pytest.approx(0.02)  # of the bought volume
    with pytest.raises(ValueError, match="minutes"):
        df.difference_from_candles(flow.iloc[1:], candles)
