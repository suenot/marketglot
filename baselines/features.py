"""Causal features of one-minute candles and the two targets the baselines predict.

Row ``t`` uses candles up to and including the close of minute ``t``. Windows are counted
in rows, so the candles must be continuous (``load_candles`` checks that).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAY = 1440
WEEK = 7 * DAY
EPS = 1e-9
VOLATILITY_FLOOR = 1e-7


def build_features(candles: pd.DataFrame) -> pd.DataFrame:
    close, high, low, volume = (candles[name].astype(float) for name in ("close", "high", "low", "volume"))
    log_close = np.log(close)
    squares = log_close.diff().fillna(0.0) ** 2
    minute_volatility = np.sqrt(squares.rolling(DAY).sum()) / np.sqrt(DAY) + EPS

    features = {}
    for window in (1, 5, 15, 30, 60, 240, DAY):
        features[f"return_{window}"] = log_close.diff(window) / (minute_volatility * np.sqrt(window))
    for window in (5, 15, 60, 240, DAY, WEEK):
        realized = np.sqrt(squares.rolling(window).sum() / window)
        features[f"volatility_{window}"] = np.log(realized + VOLATILITY_FLOOR)

    log_volume = np.log1p(volume)
    for window in (1, 5, 15, 60):
        features[f"volume_{window}"] = log_volume.rolling(window).mean() - log_volume.rolling(DAY).mean()
    signed_volume = 2 * candles["taker_buy_volume"].astype(float) - volume
    for window in (1, 5, 15, 60, 240):
        features[f"imbalance_{window}"] = signed_volume.rolling(window).sum() / (volume.rolling(window).sum() + EPS)

    for window in (20, 60, 240):
        distance = close / close.rolling(window).mean() - 1
        features[f"sma_{window}"] = distance / (minute_volatility * np.sqrt(window))
    lowest, highest = low.rolling(60).min(), high.rolling(60).max()
    features["range_position_60"] = (close - lowest) / (highest - lowest + EPS)

    time = pd.to_datetime(candles["ts_us"], unit="us", utc=True).dt
    angle = (time.hour + time.minute / 60) * np.pi / 12
    features["hour_sin"], features["hour_cos"] = np.sin(angle), np.cos(angle)
    features["weekday"] = time.day_of_week
    return pd.DataFrame(features).astype(np.float32)


def traded_until_exit(candles: pd.DataFrame, horizon: int) -> np.ndarray:
    """True where every candle from the signal to the exit of its trade has trades.

    The Binance archive repeats the last price with zero volume for some minutes, also when the
    market moved (74 minutes on 2024-10-28). A label there is wrong, and order flow would know
    the price before the candles do.
    """
    empty = np.r_[0, np.cumsum(candles["volume"].to_numpy() == 0)]
    after_exit = np.minimum(np.arange(len(candles)) + horizon + 2, len(candles))
    return empty[after_exit] == empty[:-1]


def direction_target(candles: pd.DataFrame, horizon: int) -> np.ndarray:
    """Return of a trade opened at the next open and closed ``horizon`` minutes later."""
    opens = candles["open"].to_numpy(float)
    target = np.full(len(opens), np.nan)
    target[: -horizon - 1] = opens[1 + horizon:] / opens[1:-horizon] - 1
    return target


def volatility_target(candles: pd.DataFrame, horizon: int) -> np.ndarray:
    """Log of the realized volatility per minute over the next ``horizon`` minutes."""
    log_close = np.log(candles["close"].to_numpy(float))
    squares = np.cumsum(np.diff(log_close, prepend=log_close[0]) ** 2)
    target = np.full(len(squares), np.nan)
    realized = np.sqrt((squares[horizon:] - squares[:-horizon]) / horizon)
    target[:-horizon] = np.log(realized + VOLATILITY_FLOOR)
    return target
