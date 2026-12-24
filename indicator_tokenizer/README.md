# indicator_tokenizer

Compute classic technical indicators from OHLCV and bucketize each one into its own discrete vocabulary of "indicator tokens" for downstream sequence models.

## Idea

Continuous indicator values are hard to feed directly into token-based models. This project maps each indicator into a small set of discrete bins, so a bar becomes a tuple of integer tokens (one per indicator). Two bucketization strategies are used:

- **Fixed thresholds** for indicators with well-known semantic levels (RSI overbought/oversold, Bollinger %B 0/1 bands).
- **Quantile cut points** fitted on training data for indicators without natural levels (MACD histogram, ATR, volume ratio, price-vs-SMA).

MACD histogram and ATR are fractions of the close price, so a bin means the same thing at any price of the asset. Indicators are computed on the continuous candle series, never inside a model window. They start again after a gap in the candles. The first 19 bars of a series have no full rolling window, and their rolling indicators are 0.

Each indicator keeps a reserved `PAD` (0) and `SPECIAL` (1) id via an offset of 2, so vocab size = number of bins + 2.

## Indicators & vocab sizes

| Indicator        | Strategy | Bins | Vocab size | Boundary file                 |
| ---------------- | -------- | ---- | ---------- | ----------------------------- |
| RSI              | fixed    | 5    | 7          | `boundaries/rsi.npy`          |
| MACD histogram   | quantile | 7    | 9          | `boundaries/macd_hist.npy`    |
| Bollinger %B     | fixed    | 5    | 7          | `boundaries/bollinger_pctb.npy` |
| ATR              | quantile | 6    | 8          | `boundaries/atr.npy`          |
| Volume ratio     | quantile | 5    | 7          | `boundaries/volume_ratio.npy` |
| Price vs SMA     | quantile | 5    | 7          | `boundaries/price_vs_sma.npy` |

Vocab size includes the 2 reserved ids (`PAD`, `SPECIAL`).

## Layout

```
indicators/
  computer.py     # IndicatorComputer: RSI, MACD hist, BB %B, ATR, volume ratio, price vs SMA from OHLCV
  tokenizer.py    # FixedBoundaries / QuantileBoundaries / IndicatorTokenizer (fit, encode, save, load)
dataset.py        # CandleIndicatorDataset: windows of candle and indicator tokens, shared by projects 3, 5 and 6
scripts/
  fit.py                 # fit quantile boundaries on training data, save boundaries/*.npy
  inspect_indicators.py  # print per-indicator min/max/mean/std for sanity checks
configs/
  default.yaml    # symbol, train month range, folder of the boundaries
boundaries/       # committed fitted artifacts (one .npy per indicator)
tests/            # computer, tokenizer, dataset and scripts
```

## Boundaries are committed

`boundaries/*.npy` hold the fitted quantile cut points (and fixed thresholds) for each indicator. They are the only data files intentionally kept in git — raw `*.parquet` / `*.csv` klines are gitignored. This lets the tokenizer be loaded and applied without re-running the fit.

## Quickstart

Install once from the repository root ([how](../README.md#quickstart)). The commands
below run from this folder.

Run tests:

```bash
pytest -q
```

Fit quantile boundaries on training klines, then load and encode in code:

```bash
python scripts/fit.py --config configs/default.yaml   # writes boundaries/*.npy
python scripts/inspect_indicators.py --months 3       # min, max, mean and std of each indicator
```

```python
from pathlib import Path
from indicator_tokenizer.indicators.computer import IndicatorComputer
from indicator_tokenizer.indicators.tokenizer import IndicatorTokenizer

indicators = IndicatorComputer().compute_all(ohlcv)   # ohlcv: dict of open/high/low/close/volume arrays
tok = IndicatorTokenizer()
tok.load(Path("boundaries"))                          # load fitted boundaries
tokens = tok.encode(indicators)                       # dict[str, np.ndarray] of int tokens
```

`scripts/fit.py` reads one-minute candles from `<data>/<symbol>/klines_1m/`, where `<data>` is `MARKETGLOT_DATA` (default `<repo>/data`). `python -m common.download_klines` fills it.

## Status

Code complete. Boundaries are fitted on the training split, 2023-02 to 2025-06 (29 months, 1,268,640 candles).

Part of the [marketglot](../README.md) monorepo.
