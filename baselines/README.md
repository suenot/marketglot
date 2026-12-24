# Baselines

Is there anything to learn from one-minute candles at all? Before a network is trained on a new
target or new data, a cheap model has to show a signal there. This folder has that check:
LightGBM and linear models on 29 causal features, tested walk-forward.

```bash
uv pip install -e ".[baselines]"          # from the repository root
python -m common.download_klines --symbol BTCUSDT --start 2023-02 --end 2026-02
python -m baselines.walk_forward --out runs/baselines.json
```

It takes about a minute on a laptop. On macOS LightGBM also needs `brew install libomp`.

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
- **Holdout.** Months from 2026-03 on are refused by the script. They stay unseen until the rules
  of a strategy are frozen.

Nothing was tuned, but the test months 2025-11 to 2026-02 had already been used by project 1.
Treat the numbers as exploratory.

## Result, BTCUSDT futures, 210,144 signals

**Direction: no edge after costs.** The mean move over an hour is 33 bps. A round trip costs 8 bps in
commission and about 18 bps with slippage. The models earn less than 1 bp per signal before costs,
and every interval includes zero.

| Model | Rank IC | Hit rate | Gross, bps per signal | Strongest 10%, bps |
|---|---|---|---|---|
| LightGBM | 0.021 | 50.7% | 0.44 [-0.15, 1.00] | 2.24 [-0.46, 5.07] |
| Ridge | 0.016 | 50.9% | 0.23 [-0.42, 0.84] | 1.02 [-1.20, 3.13] |
| Reversal of the last hour | 0.036 | 51.7% | 0.16 [-0.31, 0.62] | 0.38 [-1.82, 2.48] |

The strongest 10% are picked inside each test period, so that column is slightly optimistic.

| LightGBM trades | Trades | No costs | Commission | Commission and slippage |
|---|---|---|---|---|
| Every signal | 16,170 | -21.6% | -100% | -100% |
| Forecast above 8 bps | 7,086 | +131.3% | -99.2% | -100% |
| Forecast above 18 bps | 2,660 | +75.0% | -79.2% | -98.5% |

**Volatility: predictable.** LightGBM beats HAR in all eight periods.

| Model | R² | Median QLIKE (lower is better) |
|---|---|---|
| Volatility of the last hour | 0.640 | 0.085 |
| HAR | 0.703 | 0.069 |
| LightGBM | 0.757 | 0.056 |

A volatility forecast is not a trade by itself. It can size positions, set stops or decide when not
to trade.
