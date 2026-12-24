import numpy as np
import pandas as pd

from baselines.features import build_features, direction_target, traded_until_exit, volatility_target

MINUTE = 60_000_000


def candles(n: int = 12_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 30_000 * np.exp(np.cumsum(rng.standard_normal(n) * 5e-4))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.standard_normal(n) * 1e-5)
    volume = rng.exponential(10, n)
    return pd.DataFrame({
        "ts_us": np.arange(n, dtype=np.int64) * MINUTE,
        "open": open_,
        "high": np.maximum(open_, close) * 1.0002,
        "low": np.minimum(open_, close) * 0.9998,
        "close": close,
        "volume": volume,
        "taker_buy_volume": volume * rng.random(n),
    })


def test_features_do_not_see_later_candles():
    full = candles()
    cut = 11_000
    changed = full.copy()
    prices = ["open", "high", "low", "close"]
    changed.loc[cut:, prices] *= 3
    changed.loc[cut:, ["volume", "taker_buy_volume"]] *= 50

    before, after = build_features(full), build_features(changed)

    pd.testing.assert_frame_equal(before.iloc[:cut], after.iloc[:cut])
    assert not before.iloc[cut:].equals(after.iloc[cut:])


def test_features_are_complete_after_one_week_of_history():
    features = build_features(candles())

    assert np.isfinite(features.iloc[10_080:].to_numpy()).all()
    assert features.iloc[:10_079].isna().any(axis=1).all()


def test_direction_enters_at_the_next_open_and_leaves_after_the_horizon():
    data = candles(20)
    data["open"] = np.arange(100.0, 120.0)

    target = direction_target(data, horizon=5)

    assert target[0] == 106 / 101 - 1
    assert target[13] == 119 / 114 - 1
    assert np.isnan(target[14:]).all()


def test_volatility_counts_only_the_minutes_after_the_signal():
    data = candles(20)
    data["close"] = 100.0
    data.loc[10:, "close"] = 101.0  # a single move, inside minute 10

    target = volatility_target(data, horizon=5)
    calm = target[0]

    assert (target[5:10] > calm).all()
    assert target[4] == calm and target[10] == calm
    assert np.isnan(target[15:]).all()


def test_a_label_that_touches_a_candle_without_trades_is_not_usable():
    data = candles(20)
    data.loc[10, "volume"] = 0.0

    usable = traded_until_exit(data, horizon=5)

    # row 4 enters at the open of row 5 and leaves at the open of row 10
    assert usable[:4].all() and usable[11:].all()
    assert not usable[4:11].any()
