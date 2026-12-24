import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from baselines.order_book import build_order_book_features, load_minutes, minutes_of, outcome
from baselines.tests.test_features import candles
from baselines.tests.test_walk_forward import planted, write_months

DAY = 1440
SECOND = 1_000_000


def seconds_of(data: pd.DataFrame, waiting: np.ndarray | float = 0.0, seed: int = 1) -> pd.DataFrame:
    """A book around the close of every candle; ``waiting`` from -1 to 1 moves orders from asks to bids."""
    n, rng = len(data) * 60, np.random.default_rng(seed)
    waiting = np.broadcast_to(waiting, len(data)).repeat(60)
    middle = data["close"].to_numpy(float).repeat(60)
    book = {"ts_us": data["ts_us"].to_numpy().repeat(60) + np.tile(np.arange(60), len(data)) * SECOND}
    for side, sign in (("bid", 1), ("ask", -1)):
        strength = 1 + sign * waiting / 2
        book[f"{side}_price_1"] = middle - sign * 0.05
        book[f"{side}_quantity_1"] = rng.exponential(3, n) * strength
        book[f"{side}_depth_2"] = 5 + rng.exponential(20, n) * strength
        book[f"{side}_added"] = rng.exponential(20, n)
        book[f"{side}_removed"] = rng.exponential(20, n)
    book["order_flow"] = rng.standard_normal(n) * 10
    return pd.DataFrame(book)


def test_a_minute_holds_averages_of_its_seconds_and_the_last_price():
    seconds = seconds_of(candles(3))
    seconds["bid_quantity_1"], seconds["ask_quantity_1"] = 3.0, 1.0
    seconds["bid_price_1"], seconds["ask_price_1"] = 9_999.0, 10_001.0
    seconds.loc[119, ["bid_price_1", "ask_price_1"]] += 1

    minutes = minutes_of(seconds)

    assert minutes["ts_us"].tolist() == candles(3)["ts_us"].tolist()
    assert minutes["top_balance"].tolist() == pytest.approx([0.5] * 3)
    assert minutes["middle"].tolist() == [10_000, 10_001, 10_000]
    # three of four coins wait to buy, so the weighted price is three quarters of the way to the ask
    assert minutes["weighted_price"][0] == pytest.approx(0.5)
    assert minutes["spread"][0] == pytest.approx(2.0)
    assert minutes["order_flow"][1] == pytest.approx(seconds["order_flow"][60:120].sum())


def test_a_minute_is_unknown_without_its_last_second_or_half_of_the_others():
    seconds = seconds_of(candles(4))
    seconds.loc[59, "bid_price_1"] = np.nan
    seconds.loc[60:91, "ask_depth_2"] = np.nan
    seconds.loc[120:140, "bid_price_1"] = np.nan

    known = minutes_of(seconds).drop(columns="ts_us").notna()

    assert known.all(axis=1).tolist() == [False, False, True, True]
    assert not known[:2].any(axis=None)


def test_features_do_not_see_later_seconds():
    data, cut = candles(3 * DAY), 2 * DAY + 700
    seconds = seconds_of(data)
    later, changed = data.copy(), seconds.copy()
    later.loc[cut:, ["open", "high", "low", "close", "volume"]] *= 1.001
    changed.loc[cut * 60:, changed.columns != "ts_us"] *= 1.01

    before = build_order_book_features(minutes_of(seconds), data)
    after = build_order_book_features(minutes_of(changed), later)

    pd.testing.assert_frame_equal(before.iloc[:cut], after.iloc[:cut])
    assert not before.iloc[cut:].equals(after.iloc[cut:])


def test_features_need_an_hour_of_the_same_day():
    data = candles(4 * DAY)
    second_and_fourth = data["ts_us"].to_numpy() // (DAY * 60 * SECOND)
    second_and_fourth = (second_and_fourth - second_and_fourth[0]) % 2 == 1

    features = build_order_book_features(minutes_of(seconds_of(data[second_and_fourth])), data)

    known = np.isfinite(features).all(axis=1).to_numpy().reshape(4, DAY)
    assert known.sum(axis=1).tolist() == [0, DAY - 60, 0, DAY - 60]
    assert not known[:, :60].any()
    assert features.shape == (4 * DAY, 26)


def test_more_waiting_bids_and_buying_give_positive_features():
    data = candles(2 * DAY)
    seconds = seconds_of(data, waiting=0.8)
    seconds["order_flow"] = 5.0
    seconds["bid_added"] = seconds["ask_removed"] = 30.0

    last = build_order_book_features(minutes_of(seconds), data).iloc[-1]

    for name in ("top_balance_15", "near_balance_1", "order_flow_60", "net_added_5", "weighted_price_15"):
        assert last[name] > 0, name


def test_only_the_days_of_the_rule_are_loaded_and_all_of_them(tmp_path):
    data = candles(5 * DAY)
    start = pd.Timestamp(data["ts_us"][0], unit="us")
    days = [str((start + pd.Timedelta(days=i)).date()) for i in range(5)]
    for i, day in enumerate(days[:4]):
        seconds_of(data[i * DAY: (i + 1) * DAY]).to_parquet(tmp_path / f"{day}.parquet")

    minutes = load_minutes(tmp_path, days[1:4:2])

    assert minutes["ts_us"].tolist() == data["ts_us"][np.r_[DAY: 2 * DAY, 3 * DAY: 4 * DAY]].tolist()
    with pytest.raises(FileNotFoundError, match=days[4]):
        load_minutes(tmp_path, days)


@pytest.mark.parametrize("trades, net, strongest, expected", [
    (150, [0.5, 9.0], [10.0, 30.0], "pass"),
    (20, [0.5, 9.0], [10.0, 30.0], "pass"),
    (150, [-9.0, -0.5], [10.0, 30.0], "reject"),
    (150, [-9.0, 0.5], [1.0, 9.0], "undecided"),
    (20, [-9.0, -0.5], [10.0, 30.0], "undecided"),
    (20, [-9.0, 0.5], [1.0, 9.0], "reject"),
    (0, None, [1.0, 17.9], "reject"),
    (0, None, [1.0, 18.1], "undecided"),
])
def test_the_rule_of_the_step_was_fixed_before_the_first_run(trades, net, strongest, expected):
    report = {
        "money": {"m/18bps/commission+slippage": {"trades": trades, "net_bps_ci": net}},
        "direction": {"m": {"top_decile_bps_ci": strongest}},
    }

    assert outcome(report, "m") == expected


def test_the_command_finds_a_planted_signal_in_the_book_on_sampled_days(tmp_path):
    pytest.importorskip("lightgbm")
    # Waiting orders of an hour pull the price of the next hour.
    data, rng = planted(0.0), np.random.default_rng(6)
    waiting = np.sign(rng.standard_normal(len(data) // 60)).repeat(60)
    pull = np.exp(np.cumsum(np.r_[np.zeros(60), waiting[:-60]] * 2e-4))
    prices = ["open", "high", "low", "close"]
    data[prices] = data[prices].mul(pull, axis=0)
    write_months(tmp_path / "BTCUSDT" / "klines_1m", data)
    folder = tmp_path / "BTCUSDT" / "book_1s"
    folder.mkdir()
    for first in range(0, len(data), 3 * DAY):
        part = slice(first, first + DAY)
        day = pd.Timestamp(data["ts_us"][first], unit="us").date()
        seconds_of(data[part], waiting[part], seed=first).to_parquet(folder / f"{day}.parquet")

    out, ledger = tmp_path / "report.json", tmp_path / "trials.jsonl"
    run = subprocess.run(
        [sys.executable, "-m", "baselines.order_book", "--start", "2024-01-01", "--every", "3",
         "--first", "2024-03", "--last", "2024-05", "--out", str(out), "--ledger", str(ledger)],
        env={**os.environ, "MARKETGLOT_DATA": str(tmp_path)}, capture_output=True, text=True,
    )
    assert run.returncode == 0, run.stderr
    report = json.loads(out.read_text())

    # 20 sampled days end before the embargo, but the candle features need a week before the first one
    assert report["days"] == {"training": [17], "tested": 24}
    assert set(report["direction"]) == {"lgbm", "ridge", "lgbm_orderbook", "ridge_orderbook"}
    assert report["direction"]["ridge_orderbook"]["ic"] > report["direction"]["ridge"]["ic"] + 0.2
    assert report["order_book"]["ridge_orderbook"] == "pass"
    assert report["price_gap_bps"]["median"] == pytest.approx(0, abs=0.1)

    trials = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert [trial["kind"] for trial in trials].count("direction") == 12
    assert {trial["result"]["days"] for trial in trials if trial["kind"] == "direction"} == {24}
    assert all(trial["config"]["days"] == "every 3 from 2024-01-01" for trial in trials)
    boosted = next(trial["config"] for trial in trials if trial["config"]["data"] != ["candles"])
    assert boosted["data"] == ["candles", "order book of Bybit"] and boosted["features"] == 55
