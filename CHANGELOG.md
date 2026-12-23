# Changelog

All notable changes to the marketglot research projects are recorded here.

## Unreleased

### Fixed

- `moe_trading_agent`: training with the default config stopped at start, because `lr: 3e-4`
  was read as text. It is now `3.0e-4`, and a test builds the optimizer from the config.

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

- Point the token-first default config at the actual server1 klines root.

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
