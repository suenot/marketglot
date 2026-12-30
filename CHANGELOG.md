# Changelog

All notable changes to the marketglot research projects are recorded here.

## Unreleased

## 0.10.1 - 2026-12-30

### Fixed

- `Trainer` saves checkpoints on Windows: the temporary file is closed before it replaces the old checkpoint (#26, thanks @KasenDing).

## 0.10.0 - 2026-12-29

### Changed

- The seven task notebooks install the `marketglot` package from this repository and import it, instead of carrying copies of its code (#15, #25, thanks @KasenDing). A fix in the package now reaches the notebooks.

### Removed

- The notebook builders `tasks/_build_*.py`: the notebooks are edited directly.

## 0.9.0 - 2026-12-24

Step 2 of the roadmap: every tested configuration is now on record, and the best one is corrected for the number of tries.

### Added

- `baselines/trials.jsonl`, the trial ledger: one line per tested configuration with its data, model settings, threshold,
  costs and result. `python -m baselines.walk_forward` writes it before it shows the report, `--ledger` sets another file (#22).
- The report names the best direction configuration of the whole ledger with its deflated Sharpe ratio (Bailey and López de
  Prado, 2014), and `common/trials.py` does the same for any other experiment.
- The ledger starts with the 33 configurations tested since 0.7.0, 22 of them for direction. All published numbers came out
  the same. The best one has a Sharpe ratio of -1.22 a year after costs, where luck alone would give 1.37.

### Changed

- Roadmap: a search passes only when the deflated Sharpe ratio of its best configuration is at least 0.95, in addition to
  the rule of its step. The order book is next. Its 60 days are enough to reject the idea, not to confirm it.

## 0.8.0 - 2026-12-24

Step 1 of the roadmap is finished: book depth and open interest add nothing that can be traded, and they make the
volatility forecast worse.

### Added

- `python -m common.download_daily` downloads the book depth and the open interest that Binance publishes by day, each
  file checked against the published SHA-256.
- `python -m baselines.walk_forward --book` compares LightGBM on candles with LightGBM on candles, book depth and open
  interest, on the same signals and with a rule and a list of features written before the run (#20).
- Result: direction fails, -14.6 bps per trade after costs [-17.1, -12.2]. Volatility fails, with a higher error in 8 of
  8 periods, 4.4% on average. Before costs there may be a weak direction signal, about 1 bp per signal against 18 bps of
  costs.
- `docs/data_sources.md` lists what is wrong in this archive: missing days, a month in 2025 that repeats one snapshot,
  five days with a book 3 to 6% away from the market, and how late the open interest appears.

### Changed

- Roadmap: step 1 is closed, the trial ledger is next. If the order book in step 3 fails for direction too, direction at
  these horizons is closed.
- Downloads from the Binance archive are repeated when the connection breaks.

## 0.7.0 - 2026-12-24

Step 1 of the roadmap: does order flow add anything to one-minute candles? For direction no, for volatility a little.

### Added

- `python -m common.download_flow` turns the Binance archive of trades into one row per minute: buyers and sellers
  by trade size, volume by price, volatility inside the minute, price impact. Checked against the published SHA-256
  and against the volume of the candles.
- `python -m baselines.walk_forward --flow` compares LightGBM on candles with LightGBM on candles and order flow,
  on the same signals and with a pass rule written before the first run (#18).
- Result: direction fails, -16.1 bps per trade after costs [-19.1, -12.8]. Volatility passes, with a lower error in
  8 of 8 periods, but only by 1.8%. Most of that comes from volatility inside the minute, not from who trades.
- The money report shows the net result per trade in bps with a 95% interval.

### Changed

- Roadmap: project 9 stays frozen, its footprint features miss the bar on their own. Two conditions are stated more
  exactly after the result: project 1 comes back for direction only when direction passes, or for volatility when
  step 4 passes; project 9 needs 7 of 8 periods.
- The baselines README reports trades in bps per trade instead of compounded percent. The compounded result of the
  "every signal" row before costs went from -21.6% to +90.7% when 99 of 210,144 signals were dropped, so it says little.

### Fixed

- The baselines used 192 candles in which the Binance archive repeats the last price although the market traded.
  Signals whose trade touches a candle without volume are now left out. The conclusions stay the same.

## 0.6.1 - 2026-12-24

### Added

- `docs/research/audit-2026-12.md`: what the models have shown, which bugs were found, rules for the next experiments.
  New finding: the trained Transformer predicts whether the price will move, not where. Its direction is right in
  51.4% of cases, with an interval that includes 50%.
- `docs/research/related-work.md`: 33 papers and the open source tools worth taking, with licenses.
- A roadmap in `projects.md`: which projects continue, which are frozen and what brings each one back.
- `docs/data_sources.md` lists free Binance data the project does not use yet. `aggTrades` has the aggressor side that
  the design of project 9 assumed to be missing.

### Changed

- The Kronos notes no longer claim a marginal edge: 58.3% against 53.7% on 288 windows is not significant.
- `docs/superpowers/` is marked as an archive.

## 0.6.0 - 2026-12-24

### Added

- `baselines/`: LightGBM and linear models on candles, tested walk-forward over 2024-03 to 2026-02
  with `python -m baselines.walk_forward`. No direction edge after costs: under 1 bp per signal
  against 8 to 18 bps for a round trip. The volatility of the next hour is predictable, R² 0.76
  against 0.70 for HAR.
- The baselines refuse candles from 2026-03 on. These months stay unseen until the rules of a
  strategy are frozen.

## 0.5.0 - 2026-12-24

### Added

- Projects 3, 5 and 6 have `scripts/backtest.py` and the same evaluation report as project 1,
  so all four can be compared by money and against "always FLAT".

### Changed

- Projects 3, 5 and 6 read candles and indicators through one dataset, `CandleIndicatorDataset`.
  It labels, splits and drops windows with a gap in time exactly as project 1 does.
  `moe_trading_agent` now gets the high-low range and log volume as its candle buckets.
- ATR and MACD histogram are fractions of the close price. In dollars their bins followed the
  price of BTC: in 2023-02 the lowest ATR bin held 41% of the candles instead of 17%.
  The committed boundaries are fitted again on 2023-02 to 2025-06, so models trained on
  indicator tokens before 0.5.0 have to be trained again.
- Order book samples store `ts_us` in microseconds instead of `ts` in milliseconds.
  Rebuild existing `.npz` files with `build_samples.py --force`.

### Fixed

- `orderbook_encoder`: a snapshot taken in the middle of an hour was applied at the start of that
  hour, so samples could see the book up to 30 minutes ahead. Snapshots after a reconnect were ignored,
  and a hole in the updates was filled with a stale book. The book is now rebuilt by update id.
  On three real hours it gives 10,306 samples instead of 8,559, all equal to an independent replay.
- Indicators are computed on the continuous candle series. They used to start again in every
  128-candle window, which changed 4 to 17% of the indicator tokens.
- `kronos_baseline`: `prepare_csv.py` exports the training split only. `--days` used to take the most
  recent days, which put test months into finetuning: a predictor finetuned on such a CSV has to be
  trained again in a new `--out-dir`. `evaluate.py` reads the test split only, not the months around it.
- `moe_trading_agent`: training with the default config stopped at start, because `lr: 3e-4`
  was read as text. It is now `3.0e-4`, and a test builds the optimizer from the config.
  The embedding sizes follow the tokenizers of the config, so finer tokens no longer crash the model.
- A price move equal to the threshold could get one label in training and another in the report
  on NumPy 1. Every window now has one label, computed once.

## 0.4.0 - 2026-12-24

### Added

- `common/`: code that every project shares. It holds the data folder, device choice,
  class weights and the backtest engine (moved from `token_first_transformer/backtest/`).
- `python -m common.download_klines` downloads one-minute candles from the public Binance
  archive and checks them against the published SHA-256, so the candle projects can be
  run on any machine.
- Tests run in GitHub Actions on every pull request.

### Changed

- **One install for the whole repository.** A single `pyproject.toml` in the root replaces
  seven, and `pytest` in the root runs every test. Imports use full names, for example
  `token_first_transformer.models.price_transformer`. The version is now one for all projects.
- Candles are read from `MARKETGLOT_DATA`, by default `data/` in the repository root.
  `data.data_dir` in a config still overrides it. The configs used to point at folders
  that existed on one machine only.
- Late fusion evaluation uses the device from its config, CUDA included.
- Teacher evaluation no longer records the data folder, so the id of a run is the same on
  every machine. Runs cached before 0.4.0 get a new id and are not picked up again.

Predictions and backtest results of the trained checkpoint are unchanged.

## 0.3.4 - 2026-12-24

### Fixed

- The data server's address and SSH details are gone from `docs/data_sources.md`
  and `footprint_encoder/SPEC.md`. Release 0.3.3 removed only one of the mentions.

## 0.3.3 - 2026-12-24

### Changed

- The Kronos scripts read candles from the folder in `MARKETGLOT_DATA` (default `data`)
  instead of a folder that existed on one machine only.

### Fixed

- `docs/data_sources.md` no longer names an internal server; `tmp/` with working
  drafts is ignored by git.

## 0.3.2 - 2026-12-23

### Changed

- The project site moved to marketglot.marketmaker.cc; the README links to the new address.

## 0.3.1 - 2026-12-23

### Added

- Link to the project site, marketglog.marketmaker.cc.

### Fixed

- Documentation: current test counts, the dependencies of `moe_trading_agent`
  (projects 1 and 2), and commands that no longer point to a local folder of one
  machine.

## 0.3.0 - 2026-09-26

### Added

- Evaluate local open decision models against the token-first Transformer and
  causal rules on the same hourly BTCUSDT signals, with resumable probability
  caches, three choice orders (including an efficient per-state sweep),
  probability scores, cost scenarios, and a local Laya adapter.

### Changed

- Document the first resumable BTCUSDT 1m training run, checkpoint location,
  negative held-out trading results, follow-up research plan, and the open
  teacher validation experiment.

## 0.2.0 - 2026-09-25

### Added

- Allow optional balanced class weights for token-first training, calculated from
  timestamp-valid training windows only.

### Fixed

- Point the token-first default config at the actual klines root.

## 0.1.3 - 2026-09-25

### Fixed

- Seed token-first model initialization and random streams for comparable runs.
- Calculate backtest profit factor from compounded monetary trade results.

## 0.1.2 - 2026-09-25

### Fixed

- Use CUDA for token-first evaluation and backtests and multimodal training and evaluation when `device: auto` runs on an NVIDIA machine.

## 0.1.1 - 2026-09-25

### Fixed

- Reuse training-fitted tokenizers for validation, evaluation, and backtests.
- Correct chronological MoE splits and the shared DOWN/FLAT/UP label order.
- Align token-first predictions with their source bars and calculate trading
  results from an equity curve with next-open fills and transaction costs.
- Exclude candle windows that cross missing or duplicated minutes.
- Restore the best base-model weights before fitting the late-fusion meta-model.
- Reject overlapping non-smoke order-book splits and labels stretched by gaps.
- Save atomic, resumable token-first checkpoints during an epoch with model,
  optimizer, scheduler, and training cursor state.
