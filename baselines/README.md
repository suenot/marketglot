# Baselines

Is there anything to learn from one-minute data at all? Before a network is trained on a new
target or new data, a cheap model has to show a signal there. This folder has that check:
LightGBM and linear models on causal features, tested walk-forward. So far on three sets of data:
candles (29 features), candles plus order flow (58 more features from Binance trades), and candles
plus book depth and open interest (47 more).

```bash
uv pip install -e ".[baselines]"          # from the repository root
python -m common.download_klines --symbol BTCUSDT --start 2023-02 --end 2026-02
python -m baselines.walk_forward --out runs/baselines.json          # candles, about 2 minutes

python -m common.download_flow --start 2023-02 --end 2026-02        # reads about 20 GB of trades
python -m baselines.walk_forward --flow --out runs/order_flow.json  # both, about 5 minutes

python -m common.download_daily --start 2023-02 --end 2026-02       # book depth and open interest
python -m baselines.walk_forward --book --out runs/book_and_interest.json

python -m common.download_orderbook --start 2023-03-01 --end 2026-02-28 --every 12   # reads about 22 GB
python -m baselines.order_book --out runs/order_book.json           # order book on 92 sampled days
```

The order book has not been run yet. Its rule is already written in [issue #24](https://github.com/suenot/marketglot/issues/24).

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
- **Book depth and open interest.** A signal uses the last book snapshot at or before its close, at most
  5 minutes old. Open interest is used 5 minutes after its stamp, because Binance shows it up to 91 seconds
  late. Repeated snapshots and snapshots more than 1% away from the market count as missing. The book is
  unknown for 5.5% of the signals, most of them in April and May 2025, when the archive repeats one snapshot
  for a month. Those signals stay in the test with empty features.
- **Trials.** Every tested configuration is recorded, see [Trial ledger](#trial-ledger).
- **Holdout.** Months from 2026-03 on are refused by the script. They stay unseen until the rules
  of a strategy are frozen.

Nothing was tuned, but the test months 2025-11 to 2026-02 had already been used by project 1.
Treat the numbers as exploratory.

## Result, BTCUSDT futures, 210,045 signals

**Direction: no edge after costs on any data.** The mean move over an hour is 33 bps.
A round trip costs 8 bps in commission and about 18 bps with slippage. The models earn less than 1 bp
per signal before costs. Only with book depth and open interest is the interval above zero.

| Model | Rank IC | Hit rate | Gross, bps per signal | Strongest 10%, bps |
|---|---|---|---|---|
| LightGBM, candles | 0.020 | 50.8% | 0.48 [-0.11, 1.05] | 1.56 [-1.29, 4.16] |
| LightGBM, candles and order flow | 0.019 | 50.6% | 0.44 [-0.14, 1.02] | 1.61 [-1.57, 4.48] |
| LightGBM, candles, book and interest | 0.032 | 51.0% | 0.96 [0.35, 1.59] | 3.24 [0.08, 6.13] |
| Ridge, candles | 0.016 | 50.9% | 0.21 [-0.44, 0.82] | 0.96 [-1.03, 3.03] |
| Reversal of the last hour | 0.036 | 51.7% | 0.16 [-0.31, 0.62] | 0.37 [-1.81, 2.46] |

The strongest 10% are picked inside each test period, so that column is slightly optimistic.

Net result per trade in bps, LightGBM:

| Forecast above | Data | Trades | No costs | Commission | Commission and slippage |
|---|---|---|---|---|---|
| 0 bps | candles | 16,165 | 0.54 [-0.24, 1.31] | -7.46 | -17.45 [-18.23, -16.68] |
| 0 bps | candles and order flow | 16,165 | 0.65 [-0.12, 1.43] | -7.35 | -17.34 [-18.11, -16.57] |
| 0 bps | candles, book and interest | 16,165 | 1.26 [0.48, 2.02] | -6.74 | -16.73 [-17.51, -15.97] |
| 8 bps | candles | 7,039 | 2.10 [0.44, 3.80] | -5.90 | -15.90 [-17.55, -14.20] |
| 8 bps | candles and order flow | 7,389 | 1.92 [0.39, 3.43] | -6.08 | -16.08 [-17.60, -14.56] |
| 8 bps | candles, book and interest | 9,517 | 2.17 [0.93, 3.41] | -5.83 | -15.82 [-17.06, -14.58] |
| 18 bps | candles | 2,605 | 1.61 [-1.98, 4.92] | -6.39 | -16.38 [-19.97, -13.08] |
| 18 bps | candles and order flow | 2,734 | 1.93 [-1.14, 5.24] | -6.07 | -16.06 [-19.13, -12.75] |
| 18 bps | candles, book and interest | 3,433 | 3.44 [0.93, 5.80] | -4.56 | -14.56 [-17.06, -12.20] |

Trades with a forecast above 8 bps do earn about 2 bps before costs. That is a quarter of the
commission alone. The best row, 3.4 bps, is still less than half of it.

**Volatility: predictable, and order flow helps a little.** LightGBM on candles beats HAR in all eight periods.
With order flow it beats itself on candles in all eight, but the error falls by only 1.8%. Book depth and
open interest make it worse in all eight: the error grows by 4.4%.

| Model | R² | MSE | Median QLIKE (lower is better) |
|---|---|---|---|
| Volatility of the last hour | 0.645 | 0.1234 | 0.084 |
| HAR | 0.707 | 0.1019 | 0.069 |
| LightGBM, candles | 0.759 | 0.0837 | 0.056 |
| LightGBM, candles and order flow | 0.764 | 0.0821 | 0.055 |
| LightGBM, candles, book and interest | 0.749 | 0.0873 | 0.060 |

A volatility forecast is not a trade by itself. It can size positions, set stops or decide when not
to trade.

## Trial ledger

The best of many tries looks good by luck alone. So every tested configuration is a line in
[`trials.jsonl`](trials.jsonl): data, number of features, model with its settings, forecast threshold,
costs and result. `walk_forward` writes the lines itself, before it shows the report. Commit the file
together with the experiment. A repeated run with the same result adds nothing, a changed result adds a line.
The same line twice, for example after a merge of two branches, counts as one trial.

The report ends with `best_trial`: the best direction configuration of the whole file, the Sharpe ratio
that luck alone would give the best of that many, and the
[deflated Sharpe ratio](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf), the probability that the
true one is above luck.

| Direction configurations | Best one | Its Sharpe ratio a year, after costs | Luck alone would give | Deflated Sharpe ratio |
|---|---|---|---|---|
| 22 | Ridge on candles, forecast above 8 bps, 45 trades | -1.22 | 1.37 | 0.00 |

All 21 configurations that traded lost money, so here is nothing to correct yet. The file is for the next searches.

**Rule for every search from now on** ([issue #22](https://github.com/suenot/marketglot/issues/22)): the best
configuration passes only when its deflated Sharpe ratio is at least 0.95, in addition to the rule of its own step.

How it is counted:

- The Sharpe ratio is that of the net return per day at 18 bps per round trip. Days without a trade count as zero.
- Every direction line is a trial, also one that never traded. Similar configurations count in full, which is strict.
- Luck is the expected best of that many configurations without skill, whose Sharpe ratios have a variance of
  `1 / (days - 1)`. The variance between the trials is the usual choice, but here it mostly shows how much each
  one pays in costs. In a simulation with such costs it rejected a true Sharpe ratio of 5 every time. The variance of
  luck found it in at least 99% of cases and passed a useless configuration in less than 1%.
- Volatility configurations are recorded, but not corrected: their rule counts periods.

What a direction configuration needs to pass, as a Sharpe ratio a year after costs (normal returns):

| Days in the test | 30 configurations | 100 configurations |
|---|---|---|
| 60 | 9.5 | 10.7 |
| 180 | 5.4 | 6.0 |
| 365 | 3.7 | 4.2 |
| 730 | 2.7 | 3.0 |

More days help much more than fewer tries.

Limits:

- The correction does not find look-ahead. A leak passes it easily, so the checks for leaks stay.
- The file starts with the experiments of 0.7.0. The first baselines of 0.6.0 are left out, because they also traded on
  candles without trades. The networks of projects 1, 3, 5 and 6 and Kronos are not in it either: their results per day were not kept.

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

## Verdict on book depth and open interest

Same rule, written in [issue #20](https://github.com/suenot/marketglot/issues/20) with the list of features
before the run. The experiment was run once.

| Question | Passes when | Result | Verdict |
|---|---|---|---|
| Direction | The 95% interval of the net result per trade is above zero: forecast above 18 bps, 18 bps of costs | -14.6 bps [-17.1, -12.2], 3,433 trades | **Fails** |
| Volatility | Lower error than LightGBM on candles in at least 7 of 8 periods | 0 of 8 | **Fails** |

After the verdict, the groups were tested apart. This part is exploratory.

| Added to the candles | Features | Rank IC | Gross, bps per signal | Net per trade, bps | Volatility error | Better periods |
|---|---|---|---|---|---|---|
| Nothing | 0 | 0.020 | 0.48 [-0.11, 1.05] | -16.4 | | |
| Book depth | 26 | 0.017 | 0.47 [-0.10, 1.08] | -15.7 | 3.2% higher | 0 of 8 |
| Open interest and long/short ratios | 21 | 0.029 | 0.80 [0.15, 1.41] | -16.5 | 2.9% higher | 0 of 8 |
| Both, and order flow | 105 | 0.033 | 1.17 [0.53, 1.80] | -16.2 | 1.6% higher | 2 of 8 |

- **Direction.** There may be a weak signal, mostly from open interest and the long/short ratios: about 1 bp per
  signal, while a round trip costs 18. It was not part of the rule, and several numbers were looked at, so it is a hint, not a result.
- **Volatility.** The last hour, 15 minutes and 4 hours of volatility give 75% of what the model learns, and the
  best new feature gives 1%. The new features mostly describe slow levels that differ from year to year, so the
  likely reason for the higher error is that the model fits the training year with them. This was not tested.
- **Limits.** This archive has the book only as volume within 1 to 5% of the price, twice a minute. It says nothing
  about the best levels and fast changes of the book, which step 3 of the [roadmap](../projects.md#roadmap) is about.
