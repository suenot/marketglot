import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from baselines.features import build_features
from baselines.tests.test_book_and_interest import book_of, metrics_of
from baselines.tests.test_features import MINUTE, candles
from baselines.tests.test_order_flow import flow_of
from baselines.walk_forward import (
    direction_report, day_bootstrap_ci, load_candles, make_folds, money_report, predict, verdict, volatility_report,
)

DAY = 1440


def timestamps(first: str, last: str) -> np.ndarray:
    minutes = pd.date_range(first, last, freq="min", inclusive="left")
    return minutes.as_unit("us").astype("int64").to_numpy()


def test_folds_keep_training_labels_away_from_the_test_period():
    ts = timestamps("2024-01-01", "2024-07-01")
    folds = make_folds(ts, first="2024-03", last="2024-06", horizon=60, train_days=30, embargo=DAY, step=5, months=2)

    assert [fold.name for fold in folds] == ["2024-03", "2024-05"]
    for fold in folds:
        start = np.searchsorted(ts, pd.Timestamp(fold.name).value // 1000)
        assert fold.train.min() >= start - 30 * DAY
        # the last training label ends one full embargo before the first test signal
        assert fold.train.max() + 1 + 60 < start - DAY
        assert fold.test.min() == start
        assert (np.diff(fold.test) == 5).all()
    assert folds[0].test.max() + 1 + 60 < folds[1].test.min()
    assert folds[1].test.max() + 1 + 60 <= len(ts) - 1


def write_month(folder, month: str, data: pd.DataFrame) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    data.to_parquet(folder / f"{month}.parquet")


def test_months_after_the_requested_one_are_not_loaded(tmp_path):
    data = candles(200)
    write_month(tmp_path, "2026-01", data[:100])
    write_month(tmp_path, "2026-02", data[100:])

    assert len(load_candles(tmp_path, "2026-01")) == 100
    assert len(load_candles(tmp_path, "2026-02")) == 200


def test_the_holdout_months_are_refused(tmp_path):
    with pytest.raises(ValueError, match="holdout"):
        load_candles(tmp_path, "2026-03")


def test_a_missing_minute_is_an_error(tmp_path):
    write_month(tmp_path, "2026-01", candles(200).drop(index=50))

    with pytest.raises(ValueError, match="gap"):
        load_candles(tmp_path, "2026-01")


def test_day_bootstrap_is_wider_than_the_naive_interval_for_clustered_values():
    rng = np.random.default_rng(0)
    day = np.repeat(np.arange(60), 100)
    values = rng.standard_normal(60)[day]  # one independent value a day, repeated

    low, high = day_bootstrap_ci(values, day)
    naive = 2 * 1.96 * values.std() / np.sqrt(len(values))

    assert low < values.mean() < high
    assert high - low > 5 * naive


def planted(strength: float) -> pd.DataFrame:
    """Taker imbalance of a minute pushes the next hour's price by ``strength`` a minute."""
    n, rng = 130 * DAY, np.random.default_rng(3)
    imbalance = np.sign(rng.standard_normal(n // 60)).repeat(60) * 0.5
    drift = np.r_[np.zeros(60), imbalance[:-60]] * strength
    close = 30_000 * np.exp(np.cumsum(rng.standard_normal(n) * 5e-4 + drift))
    data = candles(n)
    data["ts_us"] = timestamps("2024-01-01", "2025-01-01")[:n]
    data["close"] = close
    data["open"] = np.r_[close[0], close[:-1]]
    data["high"], data["low"] = data[["open", "close"]].max(axis=1), data[["open", "close"]].min(axis=1)
    data["taker_buy_volume"] = data["volume"] * (1 + imbalance) / 2
    return data


@pytest.mark.parametrize("strength, found", [(2e-4, True), (0.0, False)])
def test_the_pipeline_finds_a_planted_signal_and_nothing_in_noise(strength, found):
    data = planted(strength)
    folds = make_folds(data["ts_us"].to_numpy(), "2024-03", "2024-04", horizon=60, train_days=40, step=20, months=1)
    ridge = {"ridge": lambda: Ridge(1000.0)}

    result = predict(data, build_features(data), folds, horizon=60, direction=ridge, volatility=ridge)
    report = direction_report(result, ["ridge"])["ridge"]

    assert set(result["fold"]) == {"2024-03", "2024-04"}
    assert (report["gross_bps_ci"][0] > 0) == found
    if found:
        # the free backtest must see the same edge, and costs must lower it
        money = money_report(data, result, ["ridge"], horizon=60, gates_bps=(0,))
        assert money["ridge/0bps/free"]["pnl"] > money["ridge/0bps/commission"]["pnl"]
        assert money["ridge/0bps/free"]["pnl"] > 0
        assert money["ridge/0bps/free"]["net_bps_ci"][0] > 0
        # commission is paid twice, on entry and on exit
        paid = money["ridge/0bps/free"]["net_bps"] - money["ridge/0bps/commission"]["net_bps"]
        assert paid == pytest.approx(8, abs=0.1)


def test_the_last_day_of_the_test_counts_without_a_signal():
    data = planted(0.0)
    # signals of two days, and the last trade ends on the third
    rows = np.arange(0, 2 * DAY, 60)
    result = pd.DataFrame({"row": rows, "direction_ridge": 1.0})

    money = money_report(data, result, ["ridge"], horizon=DAY, gates_bps=(0,))

    assert money["ridge/0bps/free"]["daily"]["days"] == 3


def test_only_the_tested_days_count_when_days_are_sampled():
    data = planted(0.0)
    rows = np.r_[np.arange(0, DAY, 60), np.arange(12 * DAY, 13 * DAY, 60)]
    result = pd.DataFrame({"row": rows, "direction_ridge": 1.0})

    money = money_report(data, result, ["ridge"], horizon=60, gates_bps=(0,), days=np.unique(rows // DAY))

    # an hour in the market and the next trade from the next signal: 48 signals, every second one is taken
    assert money["ridge/0bps/free"]["daily"]["days"] == 2
    assert money["ridge/0bps/free"]["trades"] == 24


def test_the_report_cannot_replace_the_ledger(tmp_path):
    ledger = tmp_path / "trials.jsonl"
    ledger.write_text("")

    run = subprocess.run([sys.executable, "-m", "baselines.walk_forward", "--ledger", str(ledger),
                          "--out", str(tmp_path / ".." / tmp_path.name / "trials.jsonl")],
                         capture_output=True, text=True, env=os.environ | {"MARKETGLOT_DATA": str(tmp_path / "none")})

    assert run.returncode == 2
    assert "--out" in run.stderr


def test_a_broken_ledger_stops_the_run_before_the_work(tmp_path):
    ledger = tmp_path / "trials.jsonl"
    ledger.write_text('{"kind": "direc')

    run = subprocess.run([sys.executable, "-m", "baselines.walk_forward", "--ledger", str(ledger)],
                         capture_output=True, text=True, env=os.environ | {"MARKETGLOT_DATA": str(tmp_path / "none")})

    assert "JSONDecodeError" in run.stderr


def test_signals_around_candles_without_trades_are_left_out():
    data = planted(0.0)
    folds = make_folds(data["ts_us"].to_numpy(), "2024-03", "2024-03", horizon=60, train_days=40, step=20, months=1)
    hole = int(folds[0].test[100])
    data.loc[hole: hole + 10, "volume"] = 0.0

    rows = predict(data, build_features(data), folds, horizon=60, direction={}, volatility={})["row"].to_numpy()

    assert not ((rows >= hole - 61) & (rows <= hole + 10)).any()
    assert {hole - 80, hole + 20} <= set(rows)


def test_only_optional_features_may_be_empty():
    data = planted(0.0)
    folds = make_folds(data["ts_us"].to_numpy(), "2024-03", "2024-03", horizon=60, train_days=40, step=20, months=1)
    hole = folds[0].test[100:200]
    features = build_features(data).assign(extra=1.0)
    features.loc[hole, "extra"] = np.nan

    def rows(optional):
        return set(predict(data, features, folds, horizon=60, direction={}, volatility={}, optional=optional)["row"])

    assert rows(["extra"]) - rows([]) == set(hole)


def write_months(folder, data: pd.DataFrame) -> None:
    for name, part in data.groupby(pd.to_datetime(data["ts_us"], unit="us").dt.strftime("%Y-%m")):
        write_month(folder, name, part)


def run_command(folder, *options: str) -> dict:
    # A separate process: on macOS the OpenMP runtimes of torch and LightGBM can clash.
    out = folder / "out" / "report.json"
    subprocess.run(
        [sys.executable, "-m", "baselines.walk_forward", "--first", "2024-03", "--last", "2024-05",
         "--out", str(out), "--ledger", str(folder / "trials.jsonl"), *options],
        env={**os.environ, "MARKETGLOT_DATA": str(folder)}, check=True, capture_output=True,
    )
    return json.loads(out.read_text())


def test_the_command_writes_a_full_report(tmp_path):
    pytest.importorskip("lightgbm")
    write_months(tmp_path / "BTCUSDT" / "klines_1m", planted(2e-4))

    report = run_command(tmp_path)

    assert report["folds"] == ["2024-03"]
    assert set(report["direction"]) == {"lgbm", "ridge", "reversal"}
    assert set(report["volatility"]) == {"last_hour", "har", "lgbm"}
    assert report["money"]["lgbm/0bps/free"]["trades"] > 0
    assert report["direction"]["lgbm"]["gross_bps_ci"][0] > 0  # the planted signal

    ledger = tmp_path / "trials.jsonl"
    written = ledger.read_text()
    trials = [json.loads(line) for line in written.splitlines()]
    # LightGBM and ridge with three thresholds each, the reversal without one
    assert [trial["kind"] for trial in trials].count("direction") == 7
    assert [trial["kind"] for trial in trials].count("volatility") == 3
    boosted = next(trial for trial in trials if trial["config"].get("gate_bps") == 18)
    money = report["money"]["lgbm/18bps/commission+slippage"]
    assert "n_estimators=400" in boosted["config"].pop("model")
    assert boosted["config"] == {
        "symbol": "BTCUSDT", "first": "2024-03", "last": "2024-05", "horizon": 60, "data": ["candles"],
        "features": 29, "gate_bps": 18, "commission": 4e-4, "slippage": 5e-4}
    assert boosted["result"] == {"trades": money["trades"], "net_bps": money["net_bps"], **money["daily"]}
    assert boosted["result"]["days"] == 70  # March to 9 May, where the candles end
    assert report["best_trial"]["trials"] == 7
    assert report["best_trial"]["deflated_sharpe"] > 0.95

    assert run_command(tmp_path) == report
    assert ledger.read_text() == written


def test_order_flow_is_compared_with_candles_on_the_same_signals(tmp_path):
    pytest.importorskip("lightgbm")
    # Large trades of an hour push the price of the next hour; the candles do not show who traded.
    data, rng = planted(0.0), np.random.default_rng(5)
    whales = np.sign(rng.standard_normal(len(data) // 60)).repeat(60)
    push = np.exp(np.cumsum(np.r_[np.zeros(60), whales[:-60]] * 2e-4))
    prices = ["open", "high", "low", "close"]
    data[prices] = data[prices].mul(push, axis=0)
    flow = flow_of(data)
    flow["usd_buy_3"], flow["usd_sell_3"] = 1e6 * (1 + whales / 2), 1e6 * (1 - whales / 2)
    write_months(tmp_path / "BTCUSDT" / "klines_1m", data)
    write_months(tmp_path / "BTCUSDT" / "flow_1m", flow)

    report = run_command(tmp_path, "--flow")

    assert report["direction"]["lgbm_flow"]["ic"] > report["direction"]["lgbm"]["ic"] + 0.05
    assert set(report["volatility"]) == {"last_hour", "har", "lgbm", "lgbm_flow"}
    assert 0 <= report["order_flow"]["periods_with_better_volatility"] <= 1
    assert report["order_flow"]["direction_passes"] is True
    assert report["order_flow"]["net_bps_ci"] == report["money"]["lgbm_flow/18bps/commission+slippage"]["net_bps_ci"]
    assert report["best_trial"]["trials"] == 10
    assert report["best_trial"]["config"]["data"] == ["candles", "order flow"]
    assert report["best_trial"]["config"]["features"] == 87


def test_the_book_is_compared_with_candles_on_the_same_signals_even_where_it_is_missing(tmp_path):
    pytest.importorskip("lightgbm")
    # Waiting orders of an hour pull the price of the next hour.
    data, rng = planted(0.0), np.random.default_rng(6)
    waiting = np.sign(rng.standard_normal(len(data) // 60)).repeat(60)
    pull = np.exp(np.cumsum(np.r_[np.zeros(60), waiting[:-60]] * 2e-4))
    prices = ["open", "high", "low", "close"]
    data[prices] = data[prices].mul(pull, axis=0)
    book, metrics = book_of(data), metrics_of(data)
    for unit in ("usd", "quantity"):
        for side, sign in (("bid", 1), ("ask", -1)):
            book[f"{side}_{unit}_1"] *= 1 + sign * waiting.repeat(2) / 2
    lost = pd.to_datetime(book["ts_us"], unit="us").dt.strftime("%Y-%m-%d").between("2024-04-10", "2024-04-14")
    write_months(tmp_path / "BTCUSDT" / "klines_1m", data)
    write_months(tmp_path / "BTCUSDT" / "book_depth", book[~lost])
    write_months(tmp_path / "BTCUSDT" / "metrics", metrics)

    report = run_command(tmp_path, "--book")

    assert report["direction"]["lgbm_book"]["ic"] > report["direction"]["lgbm"]["ic"] + 0.05
    assert set(report["volatility"]) == {"last_hour", "har", "lgbm", "lgbm_book"}
    assert report["book_and_interest"]["direction_passes"] is True
    # the candles end on 9 May: 5 of 70 test days
    assert report["book_and_interest"]["signals_without_book"] == pytest.approx(5 / 70, abs=1e-3)
    assert report["book_and_interest"]["signals_without_interest"] == 0
    assert report["best_trial"]["config"]["data"] == ["candles", "book depth", "open interest"]
    assert report["best_trial"]["config"]["features"] == 76
    assert "order_flow" not in report


@pytest.mark.parametrize("model", ["lgbm_flow", "lgbm_book"])
@pytest.mark.parametrize("interval, periods, direction, volatility", [
    ([0.1, 5.0], 6, True, False), ([-0.1, 5.0], 7, False, True), (None, 8, False, True),
])
def test_the_rule_for_new_data_was_fixed_before_the_first_run(model, interval, periods, direction, volatility):
    report = {
        "folds": [str(i) for i in range(8)],
        "money": {f"{model}/18bps/commission+slippage": {"net_bps": None, "net_bps_ci": interval, "trades": 10}},
        "volatility": {model: {"folds_better_than_lgbm": periods}},
    }

    result = verdict(report, model)

    assert (result["direction_passes"], result["volatility_passes"]) == (direction, volatility)


def test_a_perfect_volatility_forecast_scores_one_and_zero():
    truth = np.log(np.linspace(1e-4, 1e-3, 400))
    result = pd.DataFrame({
        "row": np.arange(400) * 60, "fold": "a", "volatility": truth, "train_volatility": truth.mean(),
        "volatility_har": truth, "volatility_lgbm": truth + 0.1,
    })

    report = volatility_report(result, ["har", "lgbm"])

    assert report["har"]["r2"] == 1 and report["har"]["qlike_median"] == 0
    assert report["lgbm"]["r2"] < 1 and report["lgbm"]["qlike_median"] > 0
