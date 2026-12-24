from __future__ import annotations

import numpy as np
import pandas as pd

# The order in which every model reads the indicators.
INDICATORS = ("rsi", "macd_hist", "bollinger_pctb", "atr", "volume_ratio", "price_vs_sma")


def _ema(arr: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(arr, dtype=np.float64).ewm(span=span, adjust=False).mean().to_numpy()


def _windows(arr: np.ndarray, period: int) -> np.ndarray:
    """One row per bar from ``period - 1`` on; no rows for a shorter series."""
    if len(arr) < period:
        return np.empty((0, period), dtype=np.float64)
    return np.lib.stride_tricks.sliding_window_view(arr.astype(np.float64), period)


def _after_warmup(values: np.ndarray, period: int, length: int) -> np.ndarray:
    """Rolling values aligned to their last bar; 0 until the window is full."""
    out = np.zeros(length, dtype=np.float32)
    out[period - 1:] = values
    return out


class IndicatorComputer:
    """Computes technical indicators from OHLCV numpy arrays.

    ATR and the MACD histogram are fractions of the close, not dollars: their
    quantile boundaries are fitted once and must hold at any price level.
    """

    def rsi(self, close: np.ndarray, period: int = 14) -> np.ndarray:
        delta = np.diff(close.astype(np.float64), prepend=close[0])
        gain = np.where(delta > 0, delta, 0.0)
        loss = np.where(delta < 0, -delta, 0.0)
        avg_gain = _ema(gain, period)
        avg_loss = _ema(loss, period)
        rs = avg_gain / (avg_loss + 1e-10)
        return (100 - 100 / (1 + rs)).astype(np.float32)

    def macd_hist(
        self, close: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9,
    ) -> np.ndarray:
        c = close.astype(np.float64)
        macd_line = _ema(c, fast) - _ema(c, slow)
        signal_line = _ema(macd_line, signal)
        return ((macd_line - signal_line) / c).astype(np.float32)

    def bollinger_pctb(
        self, close: np.ndarray, period: int = 20, num_std: float = 2.0,
    ) -> np.ndarray:
        windows = _windows(close, period)
        sma, std = windows.mean(axis=-1), windows.std(axis=-1)
        lower, upper = sma - num_std * std, sma + num_std * std
        return _after_warmup((windows[:, -1] - lower) / (upper - lower + 1e-10), period, len(close))

    def atr(
        self, high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14,
    ) -> np.ndarray:
        tr = np.zeros(len(close), dtype=np.float64)
        tr[0] = high[0] - low[0]
        tr[1:] = np.maximum(
            high[1:] - low[1:],
            np.maximum(
                np.abs(high[1:].astype(np.float64) - close[:-1].astype(np.float64)),
                np.abs(low[1:].astype(np.float64) - close[:-1].astype(np.float64)),
            ),
        )
        return (_ema(tr, period) / close).astype(np.float32)

    def volume_ratio(
        self, close: np.ndarray, volume: np.ndarray, period: int = 20,
    ) -> np.ndarray:
        windows = _windows(volume, period)
        return _after_warmup(windows[:, -1] / (windows.mean(axis=-1) + 1e-10), period, len(volume))

    def price_vs_sma(self, close: np.ndarray, period: int = 20) -> np.ndarray:
        windows = _windows(close, period)
        sma = windows.mean(axis=-1)
        return _after_warmup((windows[:, -1] - sma) / (sma + 1e-10), period, len(close))

    def compute_all(self, ohlcv: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """All indicators of one series without time gaps, in ``INDICATORS`` order."""
        return {
            "rsi": self.rsi(ohlcv["close"]),
            "macd_hist": self.macd_hist(ohlcv["close"]),
            "bollinger_pctb": self.bollinger_pctb(ohlcv["close"]),
            "atr": self.atr(ohlcv["high"], ohlcv["low"], ohlcv["close"]),
            "volume_ratio": self.volume_ratio(ohlcv["close"], ohlcv["volume"]),
            "price_vs_sma": self.price_vs_sma(ohlcv["close"]),
        }

    def compute_series(self, timestamps: np.ndarray, ohlcv: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Like ``compute_all``, but indicators restart after every missing or duplicated minute."""
        cuts = np.flatnonzero(np.diff(timestamps) != 60) + 1
        edges = [0, *cuts.tolist(), len(timestamps)]
        parts = [self.compute_all({name: values[start:end] for name, values in ohlcv.items()})
                 for start, end in zip(edges, edges[1:])]
        return {name: np.concatenate([part[name] for part in parts]) for name in INDICATORS}
