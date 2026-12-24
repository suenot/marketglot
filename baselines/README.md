# Baselines

Is there anything to learn from one-minute data at all? Before a network is trained on a new
target or new data, a cheap model has to show a signal there. This folder has that check:
LightGBM and linear models on causal features, tested walk-forward. So far on two sets of data:
candles (29 features), and candles plus order flow (58 more features from Binance trades).

```bash
uv pip install -e ".[baselines]"          # from the repository root
python -m common.download_klines --symbol BTCUSDT --start 2023-02 --end 2026-02
python -m baselines.walk_forward --out runs/baselines.json          # candles, about 2 minutes

python -m common.download_flow --start 2023-02 --end 2026-02        # reads about 20 GB of trades
python -m baselines.walk_forward --flow --out runs/order_flow.json  # both, about 5 minutes
```

On macOS LightGBM also needs `brew install libomp`.

## Method

- **Folds.** Eight test periods of three months, 2024-03 to 2026-02. Each model is trained on the
  year before the period. The last training label ends more than a day before the first test signal.
- **Direction.** Return from the next open to the open 60 minutes later. Compared with a reversal
  of the last hour.
- **Volatility.** Log realized volatility of the next 60 minutes. Compared with the volatility of the
  last hour and with HAR, a linear model on the volatility of the last hour, 4 hours, day and week.
- **Money.** The shared backtest from `common/`: one position at a time, held for an hour, entered
  at the next open. A gate skips trades whose forecast is below 8 or 18 bps.
- **Intervals.** 95%, bootstrap by day, because signals inside one day overlap.
- **Candles without trades.** The Binance archive repeats the last price with zero volume for
  244 minutes of these three years, and in 192 of them the market did trade. A signal is dropped when
  a candle from the signal to the exit of its trade has no volume. Otherwise order flow would know the
  price before the candles do.
- **Holdout.** Months from 2026-03 on are refused by the script. They stay unseen until the rules
  of a strategy are frozen.

Nothing was tuned, but the test months 2025-11 to 2026-02 had already been used by project 1.
Treat the numbers as exploratory.

## Result, BTCUSDT futures, 210,045 signals

**Direction: no edge after costs, with or without order flow.** The mean move over an hour is 33 bps.
A round trip costs 8 bps in commission and about 18 bps with slippage. The models earn less than 1 bp
per signal before costs, and every interval in this table includes zero.

| Model | Rank IC | Hit rate | Gross, bps per signal | Strongest 10%, bps |
|---|---|---|---|---|
| LightGBM, candles | 0.020 | 50.8% | 0.48 [-0.11, 1.05] | 1.56 [-1.29, 4.16] |
| LightGBM, candles and order flow | 0.019 | 50.6% | 0.44 [-0.14, 1.02] | 1.61 [-1.57, 4.48] |
| Ridge, candles | 0.016 | 50.9% | 0.21 [-0.44, 0.82] | 0.96 [-1.03, 3.03] |
| Reversal of the last hour | 0.036 | 51.7% | 0.16 [-0.31, 0.62] | 0.37 [-1.81, 2.46] |

The strongest 10% are picked inside each test period, so that column is slightly optimistic.

Net result per trade in bps, LightGBM:

| Forecast above | Data | Trades | No costs | Commission | Commission and slippage |
|---|---|---|---|---|---|
| 0 bps | candles | 16,165 | 0.54 [-0.24, 1.31] | -7.46 | -17.45 [-18.23, -16.68] |
| 0 bps | candles and order flow | 16,165 | 0.65 [-0.12, 1.43] | -7.35 | -17.34 [-18.11, -16.57] |
| 8 bps | candles | 7,039 | 2.10 [0.44, 3.80] | -5.90 | -15.90 [-17.55, -14.20] |
| 8 bps | candles and order flow | 7,389 | 1.92 [0.39, 3.43] | -6.08 | -16.08 [-17.60, -14.56] |
| 18 bps | candles | 2,605 | 1.61 [-1.98, 4.92] | -6.39 | -16.38 [-19.97, -13.08] |
| 18 bps | candles and order flow | 2,734 | 1.93 [-1.14, 5.24] | -6.07 | -16.06 [-19.13, -12.75] |

Trades with a forecast above 8 bps do earn about 2 bps before costs. That is a quarter of the
commission alone.

**Volatility: predictable, and order flow helps a little.** LightGBM on candles beats HAR in all eight periods.
With order flow it beats itself on candles in all eight, but the error falls by only 1.8%.

| Model | R² | MSE | Median QLIKE (lower is better) |
|---|---|---|---|
| Volatility of the last hour | 0.645 | 0.1234 | 0.084 |
| HAR | 0.707 | 0.1019 | 0.069 |
| LightGBM, candles | 0.759 | 0.0837 | 0.056 |
| LightGBM, candles and order flow | 0.764 | 0.0821 | 0.055 |

A volatility forecast is not a trade by itself. It can size positions, set stops or decide when not
to trade.

## Verdict on order flow

The rule was written in [issue #18](https://github.com/suenot/marketglot/issues/18) before the first run,
and the experiment was run once.

| Question | Passes when | Result | Verdict |
|---|---|---|---|
| Direction | The 95% interval of the net result per trade is above zero: forecast above 18 bps, 18 bps of costs | -16.1 bps [-19.1, -12.8], 2,734 trades | **Fails** |
| Volatility | Lower error than LightGBM on candles in at least 7 of 8 periods | 8 of 8 | **Passes**, the gain is small |

After the verdict, each group of features was added to the candles alone. This part is exploratory.

| Added to the candles | Features | Lower volatility error | Better periods |
|---|---|---|---|
| Volatility inside the minute, from 1 s and 10 s prices | 12 | 1.2% | 8 of 8 |
| Flow: buyers against sellers by trade size, activity, price impact | 34 | 0.6% | 5 of 8 |
| Footprint: volume by price inside the minute | 12 | 0.3% | 5 of 8 |

So most of the gain is a finer measure of volatility, not knowledge of who trades. The footprint
features, which project 9 is built on, miss the bar of 7 periods on their own.
