import numpy as np
import pandas as pd
import pytest

from baselines.order_flow import build_flow_features, load_flow
from baselines.tests.test_features import MINUTE, candles

WEEK = 10_080


def flow_of(data: pd.DataFrame, seed: int = 1) -> pd.DataFrame:
    """Random order flow with the same volume as the candles."""
    n, rng = len(data), np.random.default_rng(seed)
    bought, price = data["taker_buy_volume"], data["close"]
    sold = data["volume"] - bought
    flow = {"ts_us": data["ts_us"], "buy_volume": bought, "sell_volume": sold,
            "buy_trades": rng.integers(1, 50, n).astype(float), "sell_trades": rng.integers(1, 50, n).astype(float)}
    share = rng.dirichlet(np.ones(5), n)
    for i in range(5):
        flow[f"usd_buy_{i}"], flow[f"usd_sell_{i}"] = share[:, i] * bought * price, share[:, i] * sold * price
    for zone in ("late", "high", "low"):
        part = rng.random(n) / 2
        flow[f"usd_buy_{zone}"], flow[f"usd_sell_{zone}"] = part * bought * price, part * sold * price
    flow["poc"] = price * (1 + rng.standard_normal(n) * 1e-4)
    flow["imbalance_levels"] = rng.integers(-3, 4, n).astype(float)
    flow["rv_1s"], flow["rv_10s"] = rng.exponential(3e-7, n), rng.exponential(2.5e-7, n)
    flow["flow_squared"], flow["flow_return"] = rng.exponential(1e10, n), rng.standard_normal(n)
    return pd.DataFrame(flow)


def test_features_do_not_see_later_flow():
    data = candles()
    flow, cut = flow_of(data), 11_000
    changed = flow.copy()
    changed.loc[cut:, changed.columns != "ts_us"] *= 7
    later_price = data.copy()
    later_price.loc[cut:, "close"] *= 3

    before, after = build_flow_features(flow, data), build_flow_features(changed, later_price)

    pd.testing.assert_frame_equal(before.iloc[:cut], after.iloc[:cut])
    assert not before.iloc[cut:].equals(after.iloc[cut:])


def test_features_are_complete_after_one_week_even_if_a_minute_has_no_trades():
    data = candles()
    flow = flow_of(data)
    flow.loc[10_500:10_520, ~flow.columns.isin(["ts_us", "poc"])] = 0.0

    features = build_flow_features(flow, data)

    assert np.isfinite(features.iloc[WEEK:].to_numpy()).all()


def test_flow_of_large_and_small_trades_is_kept_apart():
    data = candles()
    flow = flow_of(data)
    for i in range(5):
        flow[f"usd_buy_{i}"], flow[f"usd_sell_{i}"] = (0.0, 1e6) if i < 2 else (3e6, 1e6)

    last = build_flow_features(flow, data).iloc[-1]

    assert last["flow_small_60"] == pytest.approx(-1)
    assert last["flow_medium_60"] == last["flow_large_60"] == pytest.approx(0.5)


def test_flow_must_cover_the_same_minutes_as_the_candles(tmp_path):
    data = candles(200)
    data["ts_us"] += pd.Timestamp("2026-02-01").value // 1000 - 100 * MINUTE
    flow = flow_of(data)
    flow[:100].to_parquet(tmp_path / "2026-01.parquet")
    flow[100:].to_parquet(tmp_path / "2026-02.parquet")

    pd.testing.assert_frame_equal(load_flow(tmp_path, data), flow)
    assert len(load_flow(tmp_path, data[:100])) == 100
    with pytest.raises(ValueError, match="minutes"):
        load_flow(tmp_path, data.assign(ts_us=data["ts_us"] + MINUTE))
