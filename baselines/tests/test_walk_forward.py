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
from baselines.walk_forward import (
    direction_report, day_bootstrap_ci, load_candles, make_folds, money_report, predict, volatility_report,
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


def test_the_command_writes_a_full_report(tmp_path):
    pytest.importorskip("lightgbm")
    data = planted(2e-4)
    month = pd.to_datetime(data["ts_us"], unit="us").dt.strftime("%Y-%m")
    for name, part in data.groupby(month):
        write_month(tmp_path / "BTCUSDT" / "klines_1m", name, part)

    # A separate process: on macOS the OpenMP runtimes of torch and LightGBM can clash.
    subprocess.run(
        [sys.executable, "-m", "baselines.walk_forward", "--first", "2024-03", "--last", "2024-05",
         "--out", str(tmp_path / "out" / "report.json")],
        env={**os.environ, "MARKETGLOT_DATA": str(tmp_path)}, check=True, capture_output=True,
    )
    report = json.loads((tmp_path / "out" / "report.json").read_text())

    assert report["folds"] == ["2024-03"]
    assert set(report["direction"]) == {"lgbm", "ridge", "reversal"}
    assert set(report["volatility"]) == {"last_hour", "har", "lgbm"}
    assert report["money"]["lgbm/0bps/free"]["trades"] > 0
    assert report["direction"]["lgbm"]["gross_bps_ci"][0] > 0  # the planted signal


def test_a_perfect_volatility_forecast_scores_one_and_zero():
    truth = np.log(np.linspace(1e-4, 1e-3, 400))
    result = pd.DataFrame({
        "row": np.arange(400) * 60, "fold": "a", "volatility": truth, "train_volatility": truth.mean(),
        "volatility_har": truth, "volatility_lgbm": truth + 0.1,
    })

    report = volatility_report(result, ["har", "lgbm"])

    assert report["har"]["r2"] == 1 and report["har"]["qlike_median"] == 0
    assert report["lgbm"]["r2"] < 1 and report["lgbm"]["qlike_median"] > 0
