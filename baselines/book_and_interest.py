"""Causal features of the book depth and the open interest saved by common.download_daily.

Row ``t`` uses what was known at the close of minute ``t``: the last snapshot of the book up to
that moment, and the last open interest and long/short ratios stamped at least five minutes
before it, because the source publishes them after their stamp. A value that is missing or too
old is empty, not guessed: LightGBM accepts empty features.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from baselines.features import DAY, EPS

MINUTE_US = 60_000_000
WEEK = 7 * DAY
BOOK_MAX_AGE = 5 * MINUTE_US
INTEREST_DELAY = 5 * MINUTE_US
INTEREST_MAX_AGE = 15 * MINUTE_US
# A book this far outside the candle of its own minute is not the book of the market.
MAX_DISTANCE = 0.01
RATIOS = {"top_accounts": "top_accounts_ratio", "top_positions": "top_positions_ratio", "accounts": "accounts_ratio"}


def load_rows(folder: Path, candles: pd.DataFrame) -> pd.DataFrame:
    """Rows of all months of ``candles``. Gaps inside a month are normal, a month without a file is not."""
    first, last = (pd.Timestamp(edge, unit="us").to_period("M") for edge in candles["ts_us"].iloc[[0, -1]])
    files = [Path(folder) / f"{month}.parquet" for month in pd.period_range(first, last, freq="M")]
    missing = [path.stem for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{folder} has no data for {', '.join(missing)}")
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)


def known_at_close(rows: pd.DataFrame, candles: pd.DataFrame, *, delay: int, max_age: int) -> pd.DataFrame:
    """The last value of every column at the close of every candle, empty when older than ``max_age``.

    A row is known ``delay`` after its stamp; its age is counted from the stamp.
    """
    close = candles["ts_us"].to_numpy() + MINUTE_US
    known = {}
    for name in rows.columns.drop("ts_us"):
        filled = rows.loc[rows[name].notna(), ["ts_us", name]]
        # the row before the first one: never known
        stamps = np.r_[np.iinfo(np.int64).min // 2, filled["ts_us"].to_numpy()]
        values = np.r_[np.nan, filled[name].to_numpy(float)]
        last = np.searchsorted(stamps + delay, close, side="right") - 1
        known[name] = np.where(close - stamps[last] <= max_age, values[last], np.nan)
    return pd.DataFrame(known)


def live_snapshots(book: pd.DataFrame, candles: pd.DataFrame) -> pd.DataFrame:
    """The book without snapshots that repeat the previous one or are far from the price of their minute."""
    values = book.drop(columns="ts_us").to_numpy()
    repeats = np.r_[False, (values[1:] == values[:-1]).all(axis=1)]
    middle = (book["bid_usd_1"] / book["bid_quantity_1"] + book["ask_usd_1"] / book["ask_quantity_1"]).to_numpy() / 2
    # a snapshot at the moment a candle closes belongs to that candle: the next one is still the future
    minute = np.searchsorted(candles["ts_us"], book["ts_us"], side="left") - 1
    low, high = (candles[name].to_numpy(float)[minute] for name in ("low", "high"))
    at_market = (middle > low * (1 - MAX_DISTANCE)) & (middle < high * (1 + MAX_DISTANCE))
    return book[~repeats & (minute >= 0) & at_market]


def mean(values: pd.Series, window: int) -> pd.Series:
    """Mean of the known minutes of a window, empty when fewer than half of them are known."""
    return values.rolling(window, min_periods=(window + 1) // 2).mean()


def build_book_features(book: pd.DataFrame, candles: pd.DataFrame) -> pd.DataFrame:
    now = known_at_close(live_snapshots(book, candles), candles, delay=0, max_age=BOOK_MAX_AGE)
    total = {level: now[f"bid_usd_{level}"] + now[f"ask_usd_{level}"] for level in (1, 2, 5)}

    def balance(level: int, window: int) -> pd.Series:
        """From -1, only asks, to 1, only bids."""
        return mean(now[f"bid_usd_{level}"] - now[f"ask_usd_{level}"], window) / mean(total[level], window)

    features = {}
    for level in total:
        for window in (1, 15, 60, 240):
            features[f"book_balance_{level}_{window}"] = balance(level, window)
        features[f"book_balance_shift_{level}"] = balance(level, 60) - balance(level, DAY)
    for level in (1, 5):
        for window in (1, 15, 60):
            features[f"book_depth_{level}_{window}"] = np.log(mean(total[level], window) / mean(total[level], DAY))
    features["book_depth_day"] = np.log(mean(total[1], DAY) / mean(total[1], WEEK))
    traded = (candles["volume"] * candles["close"]).rolling(DAY).sum().clip(lower=0) + 1.0
    features["book_depth_to_volume"] = np.log(mean(total[1], 60) / traded)
    for side in ("bid", "ask"):
        features[f"book_near_share_{side}"] = mean(now[f"{side}_usd_1"], 60) / mean(now[f"{side}_usd_5"], 60)
    features["book_variability_60"] = np.log(total[1]).rolling(60, min_periods=30).std()
    return pd.DataFrame(features).astype(np.float32)


def build_interest_features(metrics: pd.DataFrame, candles: pd.DataFrame) -> pd.DataFrame:
    columns = ["open_interest", *RATIOS.values()]
    # the source writes zero when it has no value
    positive = metrics[["ts_us"]].join(metrics[columns].where(metrics[columns] > 0))
    now = np.log(known_at_close(positive, candles, delay=INTEREST_DELAY, max_age=INTEREST_MAX_AGE))
    interest = now["open_interest"]
    step = interest.diff(5)
    usual_step = np.sqrt(mean(step**2, WEEK))

    features = {}
    for window in (5, 15, 60, 240, DAY):
        features[f"interest_change_{window}"] = interest.diff(window) / (usual_step * np.sqrt(window / 5) + EPS)
    for window in (60, DAY):
        features[f"interest_activity_{window}"] = np.sqrt(mean(step**2, window)) / (usual_step + EPS)
    features["interest_week"] = interest - mean(interest, WEEK)
    features["interest_to_volume"] = interest - np.log(candles["volume"].rolling(DAY).sum().clip(lower=0) + 1.0)
    for name, column in RATIOS.items():
        features[f"{name}_level"] = now[column]
        features[f"{name}_week"] = now[column] - mean(now[column], WEEK)
        for window in (60, DAY):
            features[f"{name}_change_{window}"] = now[column].diff(window)
    return pd.DataFrame(features).astype(np.float32)
