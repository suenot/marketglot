import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from baselines.features import build_features
from baselines.tests.test_features import MINUTE, candles
from baselines.tests.test_order_flow import flow_of
from baselines.walk_forward import (
    direction_report, day_bootstrap_ci, flow_verdict, load_candles, make_folds, money_report, predict, volatility_report,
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


def test_signals_around_candles_without_trades_are_left_out():
    data = planted(0.0)
    folds = make_folds(data["ts_us"].to_numpy(), "2024-03", "2024-03", horizon=60, train_days=40, step=20, months=1)
    hole = int(folds[0].test[100])
    data.loc[hole: hole + 10, "volume"] = 0.0

    rows = predict(data, build_features(data), folds, horizon=60, direction={}, volatility={})["row"].to_numpy()

    assert not ((rows >= hole - 61) & (rows <= hole + 10)).any()
    assert {hole - 80, hole + 20} <= set(rows)


def write_months(folder, data: pd.DataFrame) -> None:
    for name, part in data.groupby(pd.to_datetime(data["ts_us"], unit="us").dt.strftime("%Y-%m")):
        write_month(folder, name, part)


def run_command(folder, *options: str) -> dict:
    # A separate process: on macOS the OpenMP runtimes of torch and LightGBM can clash.
    out = folder / "out" / "report.json"
    subprocess.run(
        [sys.executable, "-m", "baselines.walk_forward", "--first", "2024-03", "--last", "2024-05",
         "--out", str(out), *options],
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


@pytest.mark.parametrize("interval, periods, direction, volatility", [
    ([0.1, 5.0], 6, True, False), ([-0.1, 5.0], 7, False, True), (None, 8, False, True),
])
def test_the_rule_for_order_flow_was_fixed_before_the_first_run(interval, periods, direction, volatility):
    report = {
        "folds": [str(i) for i in range(8)],
        "money": {"lgbm_flow/18bps/commission+slippage": {"net_bps": None, "net_bps_ci": interval, "trades": 10}},
        "volatility": {"lgbm_flow": {"folds_better_than_lgbm": periods}},
    }

    verdict = flow_verdict(report)

    assert (verdict["direction_passes"], verdict["volatility_passes"]) == (direction, volatility)


def test_a_perfect_volatility_forecast_scores_one_and_zero():
    truth = np.log(np.linspace(1e-4, 1e-3, 400))
    result = pd.DataFrame({
        "row": np.arange(400) * 60, "fold": "a", "volatility": truth, "train_volatility": truth.mean(),
        "volatility_har": truth, "volatility_lgbm": truth + 0.1,
    })

    report = volatility_report(result, ["har", "lgbm"])

    assert report["har"]["r2"] == 1 and report["har"]["qlike_median"] == 0
    assert report["lgbm"]["r2"] < 1 and report["lgbm"]["qlike_median"] > 0
