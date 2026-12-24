import io
import json
import zipfile
import zlib
from email.message import Message
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from common import download_orderbook as ob

DAY = "2024-02-01"
START_MS = pd.Timestamp(DAY).value // 10**6


def message(at_ms: int, bids, asks, update: int, kind: str = "delta") -> dict:
    rows = {"b": bids, "a": asks}
    data = {side: [[str(price), str(quantity)] for price, quantity in levels] for side, levels in rows.items()}
    return {"type": kind, "ts": START_MS + at_ms, "data": {"s": "BTCUSDT", "u": update, **data}}


def full_book(at_ms: int = 100, update: int = 1, levels: int = 40, step: float = 5.0, quantity: float = 1.0) -> dict:
    """Bids from 49,999 down and asks from 50,001 up; five dollars are one basis point."""
    return message(at_ms, [(49_999 - step * i, quantity) for i in range(levels)],
                   [(50_001 + step * i, quantity) for i in range(levels)], update, "snapshot")


def test_a_row_is_the_book_at_the_end_of_its_second():
    seconds = ob.book_seconds([
        full_book(at_ms=1_200),
        message(2_100, [(49_999, 3)], [(50_001, 0)], 2),
        message(2_999, [], [(50_002, 7)], 3),
        message(3_000, [(49_999, 9)], [], 4),
    ], DAY)

    assert len(seconds) == 86_400
    assert (np.diff(seconds["ts_us"]) == 1_000_000).all() and seconds["ts_us"][0] == START_MS * 1000
    top = seconds[["bid_price_1", "bid_quantity_1", "ask_price_1", "ask_quantity_1", "ask_price_2"]]
    assert top.iloc[0].isna().all()  # before the first snapshot
    assert top.iloc[1].tolist() == [49_999, 1, 50_001, 1, 50_006]
    assert top.iloc[2].tolist() == [49_999, 3, 50_002, 7, 50_006]  # a removed and a new level
    assert top.iloc[3].tolist() == [49_999, 9, 50_002, 7, 50_006]
    assert seconds["updates"][:5].tolist() == [0, 1, 2, 1, 0]


def test_a_quiet_book_is_kept_for_five_seconds():
    seconds = ob.book_seconds([full_book(at_ms=500), message(20_000, [(49_999, 2)], [], 2)], DAY)

    known = seconds["bid_price_1"].notna()
    assert known[:20].tolist() == [True] * 5 + [False] * 15
    assert known[20:26].tolist() == [True] * 5 + [False]


def test_a_lost_update_empties_the_book_until_the_next_snapshot():
    seconds = ob.book_seconds([
        full_book(at_ms=500), message(1_500, [(49_999, 2)], [], 3), message(2_500, [(49_999, 4)], [], 4),
        full_book(at_ms=3_500, update=9), message(4_500, [(49_999, 5)], [], 10),
    ], DAY)

    assert seconds["bid_quantity_1"][:5].fillna(-1).tolist() == [1, -1, -1, 1, 5]
    assert seconds["order_flow"][:5].tolist() == [0, 0, 0, 0, 4]


def test_a_crossed_book_is_empty():
    seconds = ob.book_seconds([full_book(), message(1_500, [(50_003, 1)], [], 2)], DAY)

    assert seconds["bid_price_1"].notna()[:2].tolist() == [True, False]


def test_messages_of_the_next_day_are_left_out():
    seconds = ob.book_seconds([full_book(at_ms=86_399_000), full_book(at_ms=86_400_050, quantity=8)], DAY)

    assert seconds["bid_quantity_1"].iloc[-1] == 1
    assert seconds["updates"].sum() == 1


def test_depth_counts_levels_up_to_a_distance_the_book_reaches():
    seconds = ob.book_seconds([full_book(levels=20, step=1.0)], DAY).iloc[0]

    # 20 levels one dollar apart, from 1 to 20 dollars of 50,000: 0.2 to 4 bps
    assert seconds["bid_reach"] == pytest.approx(4.0)
    assert seconds[["bid_depth_1", "ask_depth_1", "bid_depth_2", "ask_depth_3"]].tolist() == [5, 5, 10, 15]
    assert np.isnan(seconds["bid_depth_5"]) and np.isnan(seconds["ask_depth_8"])


def test_order_flow_follows_the_definition_of_cont_kukanov_and_stoikov():
    seconds = ob.book_seconds([
        full_book(quantity=2),
        message(1_100, [(49_999, 5)], [], 2),                    # bid grows by 3: +3
        message(2_100, [(50_000, 4)], [], 3),                    # a better bid: +4
        message(3_100, [(50_000, 0)], [], 4),                    # that bid is gone: -4
        message(4_100, [], [(50_000.5, 6)], 5),                  # a better ask: -6
        message(5_100, [], [(50_000.5, 0)], 6),                  # that ask is gone: +6
        message(6_100, [(49_999, 4)], [(50_001, 5)], 7),         # bid -1, ask +3: -4
    ], DAY)

    assert seconds["order_flow"][:7].tolist() == [0, 3, 4, -4, -6, 6, -4]


def test_added_and_removed_orders_are_counted_near_the_price():
    seconds = ob.book_seconds([
        full_book(quantity=2),
        # 2 bps are 10 dollars: 49,994 is near, 49,984 is not
        message(1_100, [(49_994, 5), (49_984, 50)], [(50_001, 0), (50_006, 1), (50_031, 0)], 2),
        message(1_200, [(49_994, 4)], [], 3),
    ], DAY)

    names = ["bid_added", "bid_removed", "ask_added", "ask_removed"]
    assert seconds[names].iloc[1].tolist() == [3, 1, 0, 3]
    assert seconds[names].iloc[0].tolist() == [0, 0, 0, 0]


def archive(messages) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as target:
        target.writestr("day.data", "\r\n".join(json.dumps(item) for item in messages) + "\r\n")
    return buffer.getvalue()


class Response(io.BytesIO):
    def __init__(self, body: bytes, status: int, headers: dict, broken_after: int | None):
        super().__init__(body)
        self.status, self.left, self.headers = status, broken_after, Message()
        for name, value in headers.items():
            self.headers[name] = value

    def read(self, size=-1):
        if self.left == 0:
            raise ConnectionResetError("broken")
        if self.left is not None:
            size = self.left if size < 0 else min(size, self.left)
            self.left -= size
        return super().read(size)


def serve(monkeypatch, files: dict[str, bytes], break_after=(), ranges=True):
    """Serve files by name; request number i breaks after ``break_after[i]`` bytes."""
    asked = []

    def urlopen(request, timeout):
        name, wanted = request.full_url.rsplit("/", 1)[-1], request.get_header("Range")
        limit = break_after[len(asked)] if len(asked) < len(break_after) else None
        asked.append((name, wanted))
        if name not in files:
            raise HTTPError(request.full_url, 404, "Not Found", None, None)
        body, start = files[name], int(wanted[6:-1]) if wanted and ranges else 0
        if start >= len(body):
            raise HTTPError(request.full_url, 416, "Range Not Satisfiable", None, None)
        headers = {"Content-Length": str(len(body) - start)}
        if start:
            headers["Content-Range"] = f"bytes {start}-{len(body) - 1}/{len(body)}"
        return Response(body[start:], 206 if start else 200, headers, limit)

    monkeypatch.setattr(ob, "urlopen", urlopen)
    monkeypatch.setattr(ob, "RETRY_SECONDS", 0)
    return asked


@pytest.mark.parametrize("ranges, second_request", [(True, "bytes=10-"), (False, "bytes=10-")])
def test_a_broken_download_goes_on_where_it_stopped(tmp_path, monkeypatch, ranges, second_request):
    body = bytes(range(256)) * 10
    asked = serve(monkeypatch, {"a.zip": body}, break_after=[10], ranges=ranges)

    ob.download("https://host/a.zip", tmp_path / "a.zip")

    assert (tmp_path / "a.zip").read_bytes() == body
    assert asked == [("a.zip", None), ("a.zip", second_request)]


def test_a_connection_that_breaks_after_the_last_byte_is_a_finished_download(tmp_path, monkeypatch):
    serve(monkeypatch, {"a.zip": b"x" * 100}, break_after=[100])

    ob.download("https://host/a.zip", tmp_path / "a.zip")

    assert (tmp_path / "a.zip").read_bytes() == b"x" * 100


def test_a_download_that_never_ends_is_an_error(tmp_path, monkeypatch):
    serve(monkeypatch, {"a.zip": b"x" * 100}, break_after=[0] * 100)

    with pytest.raises(OSError, match="a.zip"):
        ob.download("https://host/a.zip", tmp_path / "a.zip")


def test_a_day_becomes_one_file_and_the_archive_is_deleted(tmp_path, monkeypatch):
    body = archive([full_book(), message(1_500, [(49_999, 3)], [], 2)])
    asked = serve(monkeypatch, {f"{DAY}_BTCUSDT_ob200.data.zip": body})

    path = ob.fetch_day("BTCUSDT", DAY, tmp_path)

    assert path == tmp_path / "BTCUSDT" / "book_1s" / f"{DAY}.parquet"
    assert pd.read_parquet(path)["bid_quantity_1"][:2].tolist() == [1, 3]
    assert pq.read_metadata(path).metadata[b"source"].endswith(b"ob200.data.zip")
    assert [name for name, _ in asked] == [f"{DAY}_BTCUSDT_ob500.data.zip", f"{DAY}_BTCUSDT_ob200.data.zip"]
    assert [item.name for item in path.parent.iterdir()] == [path.name]

    assert ob.fetch_day("BTCUSDT", DAY, tmp_path) == path
    assert len(asked) == 2


def test_a_day_that_was_never_published_is_an_error(tmp_path, monkeypatch):
    serve(monkeypatch, {})

    with pytest.raises(FileNotFoundError, match=DAY):
        ob.fetch_day("BTCUSDT", DAY, tmp_path)


def test_a_damaged_archive_is_deleted_and_leaves_no_result(tmp_path, monkeypatch):
    body = bytearray(archive([full_book()]))
    body[60] ^= 0xFF
    serve(monkeypatch, {f"{DAY}_BTCUSDT_ob500.data.zip": bytes(body)})

    with pytest.raises((zipfile.BadZipFile, zlib.error)):
        ob.fetch_day("BTCUSDT", DAY, tmp_path)

    assert not [item for item in tmp_path.rglob("*") if item.is_file()]


def test_every_twelfth_day_is_taken():
    days = ob.sampled_days("2023-03-01", "2026-02-28", 12)

    assert days[:3] == ["2023-03-01", "2023-03-13", "2023-03-25"]
    assert len(days) == 92 and sum(day >= "2024-03" for day in days) == 61
    assert {pd.Timestamp(day).day_of_week for day in days} == set(range(7))
