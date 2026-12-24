import numpy as np
import pandas as pd
import pytest

from baselines.book_and_interest import build_book_features, build_interest_features, known_at_close, load_rows
from baselines.tests.test_features import MINUTE, candles

SECOND = 1_000_000
WEEK = 10_080


def book_of(data: pd.DataFrame, seed: int = 1) -> pd.DataFrame:
    """Two snapshots a minute, at second 8 and 38, around the price of the candle."""
    n, rng = len(data) * 2, np.random.default_rng(seed)
    price = data["close"].to_numpy().repeat(2)
    book = {"ts_us": data["ts_us"].to_numpy().repeat(2) + np.tile([8, 38], len(data)) * SECOND}
    for side, sign in (("bid", -1), ("ask", 1)):
        quantity = np.cumsum(rng.exponential(1000, (n, 5)), axis=1)
        for level in range(1, 6):
            book[f"{side}_quantity_{level}"] = quantity[:, level - 1]
            book[f"{side}_usd_{level}"] = quantity[:, level - 1] * price * (1 + sign * level * 0.005)
    return pd.DataFrame(book)


def metrics_of(data: pd.DataFrame, seed: int = 2) -> pd.DataFrame:
    ts_us, rng = data["ts_us"].to_numpy()[::5], np.random.default_rng(seed)
    n = len(ts_us)
    interest = 90_000 * np.exp(np.cumsum(rng.standard_normal(n) * 1e-3))
    ratios = {name: np.exp(rng.standard_normal(n) * 0.1)
              for name in ("top_accounts_ratio", "top_positions_ratio", "accounts_ratio", "taker_ratio")}
    return pd.DataFrame({"ts_us": ts_us, "open_interest": interest, "open_interest_usd": interest * 30_000, **ratios})


def test_features_do_not_see_later_rows():
    data, cut = candles(), 11_000
    later = data.copy()
    later.loc[cut:, ["open", "high", "low", "close", "volume"]] *= 1.001
    for build, rows in ((build_book_features, book_of(data)), (build_interest_features, metrics_of(data))):
        changed = rows.copy()
        after_close = changed["ts_us"] > data["ts_us"][cut]
        changed.loc[after_close, changed.columns != "ts_us"] *= 1.002

        before, after = build(rows, data), build(changed, later)

        pd.testing.assert_frame_equal(before.iloc[:cut], after.iloc[:cut])
        assert not before.iloc[cut:].equals(after.iloc[cut:])


def test_a_snapshot_at_the_close_is_not_checked_against_the_next_candle():
    data, cut = candles(), 11_000
    book = book_of(data)
    book["ts_us"] -= 8 * SECOND  # seconds 0 and 30: the first one is the close of the minute before
    book.loc[2 * cut, [name for name in book if "usd" in name]] *= 1.03
    later = data.copy()
    later.loc[cut:, "high"] *= 1.05  # the next candle reaches the price of that snapshot

    before, after = build_book_features(book, data), build_book_features(book, later)

    pd.testing.assert_frame_equal(before.iloc[:cut], after.iloc[:cut])


def test_features_are_complete_after_one_week():
    data = candles()

    for features in (build_book_features(book_of(data), data), build_interest_features(metrics_of(data), data)):
        assert np.isfinite(features.iloc[WEEK:].to_numpy()).all()


def test_a_value_is_used_from_the_first_close_after_its_delay_until_it_is_too_old():
    data = candles(12)
    rows = pd.DataFrame({"ts_us": [2 * MINUTE + 38 * SECOND], "value": [7.0]})

    now = known_at_close(rows, data, delay=0, max_age=5 * MINUTE)["value"]
    late = known_at_close(rows, data, delay=5 * MINUTE, max_age=15 * MINUTE)["value"]

    # minute 2 closes at 3:00; at the close of minute 7, at 8:00, the value is 5:22 old
    assert now.notna().tolist() == [False] * 2 + [True] * 5 + [False] * 5
    assert late.notna().tolist() == [False] * 7 + [True] * 5


def test_open_interest_is_used_five_minutes_after_its_stamp():
    data = candles()
    metrics = metrics_of(data)
    metrics["open_interest"] = np.where(metrics["ts_us"] >= 11_000 * MINUTE, 99_000.0, 90_000.0)

    change = build_interest_features(metrics, data)["interest_change_5"]

    # the candle of minute 11,004 closes at 11,005
    assert change[11_003] == 0 and change[11_004] > 0


@pytest.mark.parametrize("break_book", ["repeats", "leaves the market"])
def test_a_book_that_stands_still_or_is_far_from_the_price_is_unknown(break_book):
    data = candles()
    book = book_of(data)
    broken = slice(2 * 11_000, 2 * 11_100 - 1)
    if break_book == "repeats":
        book.loc[broken, book.columns != "ts_us"] = book.iloc[broken.start - 1, 1:].to_numpy()
    else:
        book.loc[broken, [name for name in book if "usd" in name]] *= 1.03

    balance = build_book_features(book, data)["book_balance_1_1"]

    assert balance[:11_004].iloc[WEEK:].notna().all()
    assert balance[11_005:11_099].isna().all()
    assert balance[11_100:].notna().all()


def test_an_open_interest_of_zero_is_unknown():
    data = candles()
    metrics = metrics_of(data)
    metrics.loc[2_200:2_220, ["open_interest", "open_interest_usd"]] = 0.0

    features = build_interest_features(metrics, data)

    gone = features["interest_change_5"].isna()
    assert gone[11_030:11_100].all() and not gone[WEEK:11_000].any() and not gone[11_120:].any()
    assert not np.isinf(features.to_numpy()).any()


def test_a_month_without_a_file_is_an_error(tmp_path):
    data = candles(45 * 1440)  # January and half of February 1970
    metrics_of(data)[:8_928].to_parquet(tmp_path / "1970-01.parquet")

    with pytest.raises(FileNotFoundError, match="1970-02"):
        load_rows(tmp_path, data)
    assert len(load_rows(tmp_path, data[:1440])) == 8_928


def test_more_bids_than_asks_give_a_positive_balance():
    data = candles()
    book = book_of(data)
    for unit in ("usd", "quantity"):
        book[f"bid_{unit}_1"] = book[f"ask_{unit}_1"] * 3 * (0.995 / 1.005 if unit == "usd" else 1)

    last = build_book_features(book, data).iloc[-1]

    assert last["book_balance_1_60"] == pytest.approx(0.5, abs=0.01)
    assert last["book_balance_shift_1"] == pytest.approx(0, abs=0.01)
