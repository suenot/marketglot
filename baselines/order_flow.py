"""Causal features of the order flow saved by common.download_flow.

Row ``t`` uses trades up to and including the close of minute ``t``, like the candle features.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from baselines.features import DAY, EPS, VOLATILITY_FLOOR

# Size groups of common.download_flow: below 1k and 10k dollars, up to 100k, above.
SIZES = {"small": (0, 1), "medium": (2,), "large": (3, 4)}


def load_flow(folder: Path, candles: pd.DataFrame) -> pd.DataFrame:
    """Order flow of exactly the minutes of ``candles``."""
    first, last = (str(pd.Timestamp(edge, unit="us").to_period("M")) for edge in candles["ts_us"].iloc[[0, -1]])
    files = [path for path in sorted(Path(folder).glob("*.parquet")) if first <= path.stem <= last]
    parts = [pd.read_parquet(path) for path in files]
    flow = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({"ts_us": []})
    flow = flow[flow["ts_us"].isin(candles["ts_us"])].reset_index(drop=True)
    if not np.array_equal(flow["ts_us"], candles["ts_us"]):
        raise ValueError(f"the order flow in {folder} does not cover the minutes of the candles")
    return flow


def build_flow_features(flow: pd.DataFrame, candles: pd.DataFrame) -> pd.DataFrame:
    def total(values: pd.Series, window: int) -> pd.Series:
        return values.rolling(window).sum().clip(lower=0)

    def balance(bought: pd.Series, sold: pd.Series, window: int) -> pd.Series:
        """From -1, only sellers, to 1, only buyers."""
        return (bought - sold).rolling(window).sum() / (total(bought + sold, window) + 1.0)

    sides = {size: tuple(sum(flow[f"usd_{side}_{i}"] for i in groups) for side in ("buy", "sell"))
             for size, groups in SIZES.items()}
    usd = {size: bought + sold for size, (bought, sold) in sides.items()}
    all_usd = sum(usd.values())
    trades = flow["buy_trades"] + flow["sell_trades"]
    log_close = np.log(candles["close"].astype(float))
    minute_volatility = np.sqrt((log_close.diff().fillna(0.0) ** 2).rolling(DAY).mean()) + EPS

    features = {}
    # Who trades: balance of buyers and sellers by trade size.
    for window in (1, 5, 15, 60, 240):
        for size, (bought, sold) in sides.items():
            features[f"flow_{size}_{window}"] = balance(bought, sold, window)
        features[f"flow_trades_{window}"] = balance(flow["buy_trades"], flow["sell_trades"], window)
    for window in (15, 60):
        features[f"large_share_{window}"] = (total(usd["large"], window) / (total(all_usd, window) + 1.0)
                                             - total(usd["large"], DAY) / (total(all_usd, DAY) + 1.0))
    size_now, size_day = (total(all_usd, w) / (total(trades, w) + 1.0) for w in (15, DAY))
    features["trade_size_15"] = np.log1p(size_now) - np.log1p(size_day)
    for window in (1, 5, 15, 60):
        features[f"trades_{window}"] = np.log1p(total(trades, window) / window) - np.log1p(total(trades, DAY) / DAY)

    # When and where inside the minute.
    late = flow["usd_buy_late"] + flow["usd_sell_late"]
    features["flow_late_1"] = balance(flow["usd_buy_late"], flow["usd_sell_late"], 1)
    features["late_share_1"] = late / (all_usd + 1.0)
    for window in (1, 15, 60):
        for zone in ("high", "low"):
            features[f"flow_{zone}_{window}"] = balance(flow[f"usd_buy_{zone}"], flow[f"usd_sell_{zone}"], window)
        poc_distance = (log_close - np.log(flow["poc"])) / minute_volatility
        features[f"poc_distance_{window}"] = poc_distance.rolling(window).mean()
        features[f"imbalance_levels_{window}"] = flow["imbalance_levels"].rolling(window).mean()

    # What the flow does to the price: the correlation of the two inside a second, the price
    # move per dollar against the day, and the part of the last move the flow does not explain.
    impact = {w: flow["flow_return"].rolling(w).sum() / (total(flow["flow_squared"], w) + 1.0) for w in (60, DAY)}
    for window in (60, DAY):
        scale = np.sqrt(total(flow["flow_squared"], window) * total(flow["rv_1s"], window))
        features[f"flow_return_correlation_{window}"] = flow["flow_return"].rolling(window).sum() / (scale + EPS)
    features["impact_60"] = impact[60] / (impact[DAY].abs() + 1e-15)
    signed = sum(bought - sold for bought, sold in sides.values())
    for window in (15, 60):
        explained = impact[DAY] * signed.rolling(window).sum()
        features[f"unexplained_return_{window}"] = (log_close.diff(window) - explained) / (
            minute_volatility * np.sqrt(window))

    # Volatility inside the minute, on the same scale as the candle volatility.
    for window in (1, 5, 15, 60, 240, DAY):
        for grid in ("1s", "10s"):
            features[f"volatility_{grid}_{window}"] = np.log(
                np.sqrt(total(flow[f"rv_{grid}"], window) / window) + VOLATILITY_FLOOR)
    return pd.DataFrame(features).astype(np.float32)
