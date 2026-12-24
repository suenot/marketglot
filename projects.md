# marketglot — Neural Trading Projects

**Документация (Colab, структура репо, порядок экспериментов):** [docs/README.md](docs/README.md)

Workspace for training neural network models on market data.
Data source: one-minute candles in `MARKETGLOT_DATA` (default `data/`), see [docs/data_sources.md](docs/data_sources.md).

Each project lives in its own subdirectory: `<project_name>/`.

**What to work on next:** [Roadmap](#roadmap), based on the [December 2026 audit](docs/research/audit-2026-12.md).

---

## Project 1: `token_first_transformer` — MVP

**Status:** Code complete. The first BTCUSDT 1m held-out test reached weighted F1 0.4212 but lost 87.67% after commissions; this is research, not a trading signal.

Token-based transformer classifier. Discretizes price deltas into tokens — "market language" — trains small Transformer on BTCUSDT 1m candles for 3-class prediction (UP/FLAT/DOWN).

- Input: 3 token streams (price delta, volatility bucket, volume bucket), 128 candles context
- Model: 4-layer transformer, 8 heads, dim=256, ~3.26M params
- Target: 60-candle horizon, thresholds ±0.15%
- Train: AdamW, CosineAnnealing, 5-10 epochs, MPS float32
- Backtest: sequential, SL/TP/max-hold, 0.04% commission

**Original spec (archive):** [`docs/superpowers/specs/2026-04-21-token-transformer-trading-agent-design.md`](docs/superpowers/specs/2026-04-21-token-transformer-trading-agent-design.md)

---

## Project 2: `indicator_tokenizer` — Indicator Encoding

**Status:** Code complete. Boundaries fitted on 29 months of data.

Bucketize technical indicators (RSI, MACD, Bollinger %B, ATR, Volume Ratio, Price vs SMA) into discrete tokens. Each indicator gets its own vocabulary.

- Vocab sizes: RSI=7, MACD=9, BB=7, ATR=8, VR=7, PVS=7
- Boundaries saved to `indicator_tokenizer/boundaries/*.npy` (fitted on 1,268,640 candles, 2023-02 to 2025-06)

**Output:** `indicator_tokenizer/` module with fitted quantile boundaries saved to disk.

---

## Project 3: `late_fusion_agent` — Separate Models + Meta-Model

**Status:** Code complete. Not trained.

Each data source trains its own independent model. A lightweight meta-model combines their predictions.

- Model A: PriceTransformer (candle tokens) → 3 logits
- Model B: IndicatorModel (6 indicator streams → small transformer) → 3 logits
- Meta-model: MLP on 6 concatenated logits → 3 classes
- Training: train A and B independently → collect val logits → train meta-model

**Dependencies:** projects 1 and 2 (complete).

---

## Project 4: `orderbook_encoder` — Order Book MLP Embeddings

**Status:** Code complete. Not trained: one smoke run on 1 real day (XRPUSDT/bybit), made before the book reconstruction was fixed in 0.5.0.

L2 order book data is served by the prod warehouse API (`warehouse.marketmaker.cc`, anonymous S3) — see `docs/data_sources.md`. Collector live since 2026-06-01, history grows daily; deep history available from CryptoHFTData (cryptohftdata.com).

- Pipeline: `scripts/download_data.py` (S3 hourly snapshot+delta parquet) → book reconstruction (`book/`) → 1 Hz sampling, top-20 levels per side → npz
- Input: 80-dim vector per tick `[bid_off×20, bid_qty×20, ask_off×20, ask_qty×20]`
- Architecture: deep MLP → 64-dim embedding (`OrderbookEncoder`) + linear head (`OrderbookClassifier`)
- Training objective: predict mid-price move over 60 s horizon (DOWN/FLAT/UP, ±0.05%)
- Spec: `orderbook_encoder/SPEC.md`

---

## Project 5: `multimodal_encoder` — Multi-Encoder Architecture

**Status:** Code complete. Not trained.

Single end-to-end model that processes candle tokens AND indicator tokens through separate encoders, then fuses via concatenation through shared transformer layers.

- Candle encoder: PriceTransformer embedding pattern (delta_emb + vol_emb + vb_emb → proj → 128-dim)
- Indicator encoder: 6 indicator embeddings → concat → proj → 128-dim
- Fusion: concat → 256-dim → 4-layer transformer → CLS pooling → MLP → 3 logits
- End-to-end training (unlike late_fusion which trains separately)

**Dependencies:** projects 1 and 2 (complete).

---

## Project 6: `moe_trading_agent` — Mixture of Experts

**Status:** Code complete. Not trained.

Full MoE architecture where different "experts" specialize in different market regimes. Sparse activation (top-K routing).

- Router network: top-K gating with auxiliary load-balancing loss
- 8 experts per MoE layer, top_k=2, 4 MoE transformer layers
- Same input pipeline as multimodal_encoder (candle + indicator tokens)
- Loss = CrossEntropy + 0.01 * aux_loss
- 18M params total, sparse activation

**Dependencies:** projects 1 and 2 (complete).

---

## Project 7: `diffusion_orderbook` — Diffusion Model for Microstructure

**Status:** Design stage — see [`diffusion_orderbook/SPEC.md`](diffusion_orderbook/SPEC.md). Order book data available via warehouse API (see `docs/data_sources.md`); reuses the `orderbook_encoder` data pipeline.

Two tracks (see [`docs/research/diffusion-llms.md`](docs/research/diffusion-llms.md)):

- **Track A (primary):** continuous DDPM/DDIM over order-book state vectors or a windowed "LOB-image"; denoiser conditioned on candle context (from `token_first_transformer`) via FiLM/cross-attention. Forecasting via **inpainting** the future window → mid path → 3 classes; plus a linear probe and a "microstructure surprise" score for repo-comparable evaluation.
- **Track B (v2):** discrete/masked token diffusion (LLaDA/MaskGIT style) over the market-token language for fast parallel generation — the Gemini-Diffusion direction.

**Dependencies:** projects 1 (candle context) and 4 (order book data pipeline).

---

## Project 8: `transformer_diffusion_fusion` — Combined Architecture

**Status:** Design stage — see [`transformer_diffusion_fusion/SPEC.md`](transformer_diffusion_fusion/SPEC.md). Most complex project.

- Transformer encoder: candle (+ optional indicator/footprint) tokens → context vector `c`
- Diffusion decoder (from project 7): conditioned on `c`, yields distribution features — denoiser hidden state, statistics of K sampled futures, and/or conditional "surprise" at the observed book
- Decision head: MLP over `[c ⊕ distribution-features ⊕ current-book-embedding]` → 3 logits
- Training: two-stage (recommended) or joint multi-task (`CE + λ·diffusion-MSE`)

**Dependencies:** projects 1, 4, 7 (+ optional 5, 9).

---

## Project 9: `footprint_encoder` — Footprint / Cluster-Chart Modality

**Status:** Design stage — see [`footprint_encoder/SPEC.md`](footprint_encoder/SPEC.md). A new 4th market modality.

Encodes the **footprint** (volume-at-price per bar, split by aggressive BUY vs SELL) into a per-bar embedding → transformer over bars → 3-class head.

- **Side attribution (pluggable):** the spec was written for warehouse trades, which carry no aggressor side. The public Binance `aggTrades` archive has it (see `docs/data_sources.md`), so use that first. In the spec the primary source is **order-flow inferred from L2 deltas** (ask-side consumption ≈ aggressive buys, bid-side ≈ sells — an approximation); quote-rule (trades vs reconstructed best bid/ask) and tick-rule as cross-checks; synthetic for notebooks. See `docs/data_sources.md`.
- **Per-bar features:** buy/sell/delta per price bin, cumulative delta, POC, imbalance stacks, value area, unfinished-auction flags.
- **Two representations:** footprint-as-image (CNN/MLP) and tokenized "footprint language" (feeds late-fusion / multimodal / MoE and the discrete-diffusion track).

**Dependencies:** project 4 (book reconstruction for side attribution); feeds projects 3, 5, 6, 8.

---

## Baselines

### `baselines` — cheap models, the bar for every network

**Status:** Implemented and run on 2024-03 to 2026-02. LightGBM and linear models on 29 candle features, LightGBM with
58 more features of order flow, and LightGBM with 47 more of book depth and open interest, tested walk-forward. No
direction edge after costs with any of them; next-hour volatility is predictable (R² 0.76 against 0.71 for HAR), order
flow lowers its error by 1.8%, book depth and open interest raise it by 4.4%. See
[`baselines/README.md`](baselines/README.md).

### `kronos_baseline` — external Kronos → 3-class signal

**Status:** Implemented & run locally. Wrapper (not one of the nine architectures) around the third-party MIT model **Kronos** (candles-as-language foundation model). Loads Kronos once, forecasts `horizon` candles with Monte-Carlo sampling, and reduces to a marketglot 3-class signal (DOWN/FLAT/UP, `[DOWN=0, FLAT=1, UP=2]`) + class probabilities.

- Kronos is **not vendored** — clone it and set `KRONOS_PATH` (auto-detects sibling `../Kronos`).
- CLI runs on our klines; library API is `KronosSignal.predict_signal(...) -> SignalResult`.
- Background & analysis: [`docs/research/kronos.md`](docs/research/kronos.md).

---

## Roadmap

Set on 2026-12-24 by the [audit](docs/research/audit-2026-12.md), updated the same day with the results of step 1. Papers and tools behind it: [related work](docs/research/related-work.md).

**Rule:** no network is trained until a cheap model shows a signal after costs on the same target and data.

### Decision per project

| Project | Decision | Comes back when |
|---|---|---|
| `baselines` | **Continue.** All new targets and data start here | |
| 1 `token_first_transformer` | Freeze as the reference network | Step 1 or 3 passes for direction, or step 4 passes for volatility. First change then: price step 0.01% instead of 0.05%, about 602 tokens, new checkpoint |
| 2 `indicator_tokenizer` | Keep as a library | |
| 3 `late_fusion_agent`, 5 `multimodal_encoder` | Freeze | A second data source passes step 1 or 3 on its own. In step 1 order flow passed for volatility only, book depth and open interest did not pass |
| 4 `orderbook_encoder` | **Continue with cheap models**, collect more days | Its network: step 3 passes. Compare it with [TLOB](https://github.com/LeonardoBerti00/TLOB) |
| 6 `moe_trading_agent` | Freeze | A volatility target needs more than LightGBM. Then a frozen base with small residual experts, and controls with lagged conditions |
| 7 `diffusion_orderbook` | Replace with [DeepMarket](https://github.com/LeonardoBerti00/DeepMarket) if a simulator is needed | |
| 8 `transformer_diffusion_fusion` | Freeze the design | Projects 1 and 4 both show a signal after costs |
| 9 `footprint_encoder` | Freeze the network. Its features were tested in step 1 and do not help enough: no gain in direction, 0.3% lower volatility error in 5 of 8 periods | Footprint features improve LightGBM in at least 7 of 8 periods |
| `kronos_baseline` | Keep as a reference, no finetuning | |

### Steps

| # | Step | Passes when |
|---|---|---|
| 1 | **New data in `baselines`: done.** Same folds, direction and volatility. Signed volume from Binance `aggTrades`: direction fails (-16.1 bps per trade [-19.1, -12.8]), volatility passes (8 of 8 periods, 1.8% lower error). `bookDepth` and open interest: direction fails (-14.6 [-17.1, -12.2]), volatility fails (0 of 8, 4.4% higher error) | Direction: the 95% interval of the net result per trade is above zero at 18 bps per round trip. Volatility: better than LightGBM on candles in at least 7 of 8 periods |
| 2 | **Trial ledger: done.** Every tested configuration is a line in [`baselines/trials.jsonl`](baselines/trials.jsonl), and the best one is reported with a [deflated Sharpe ratio](baselines/README.md#trial-ledger). So far 22 direction configurations, none of them earns money after costs | |
| 3 | **In progress: order book, cheap model first** ([rule](https://github.com/suenot/marketglot/issues/24), not run yet). At least 60 days, features of the book and its recent changes, a label larger than the costs. 60 days are enough to reject the idea, not to confirm it: the best of 30 configurations would need a Sharpe ratio of 9.5 a year, with 365 days 3.7 | Same as direction in step 1, and a deflated Sharpe ratio of at least 0.95 over the whole ledger |
| 4 | **Use of the volatility forecast.** Size positions or skip trades of a rule that already exists | Lower drawdown at the same net result, walk-forward |
| 5 | **A network.** Same target, data and folds as the step that passed | Beats LightGBM after costs in at least 6 of 8 periods |
| 6 | **Holdout.** Months from 2026-03 on, opened once with frozen rules | Net result above zero, then a forward run without real orders |

Step 1 has failed for direction. If step 3 fails too, direction at these horizons is closed, and the project continues with volatility only.

---

## Dependency Graph

```
token_first_transformer ──┐
                          ├── multimodal_encoder ── moe_trading_agent
indicator_tokenizer ──────┤
                          ├── late_fusion_agent
footprint_encoder ────────┘   (new 4th modality)

orderbook_encoder ──────── diffusion_orderbook ── transformer_diffusion_fusion
                                                        │
token_first_transformer ────────────────────────────────┘
```

## Build Status

| # | Project | Status |
|---|---------|--------|
| 1 | token_first_transformer | Code complete; held-out trading result negative |
| 2 | indicator_tokenizer | Code complete, boundaries fitted |
| 3 | late_fusion_agent | Code complete |
| 4 | orderbook_encoder | Code complete, pipeline checked on real data |
| 5 | multimodal_encoder | Code complete |
| 6 | moe_trading_agent | Code complete |
| 7 | diffusion_orderbook | Design stage ([SPEC](diffusion_orderbook/SPEC.md)) |
| 8 | transformer_diffusion_fusion | Design stage ([SPEC](transformer_diffusion_fusion/SPEC.md)) |
| 9 | footprint_encoder | Design stage ([SPEC](footprint_encoder/SPEC.md)) |

**Research:** diffusion language models & diffusion for markets — see [`docs/research/diffusion-llms.md`](docs/research/diffusion-llms.md); analysis of **Kronos** (candles-as-language foundation model) and what to adopt — see [`docs/research/kronos.md`](docs/research/kronos.md); [audit](docs/research/audit-2026-12.md) and [related work](docs/research/related-work.md), December 2026.

**Data sources:** OHLCV klines (`python -m common.download_klines`), order flow by minute (`python -m common.download_flow`), book depth and open interest (`python -m common.download_daily`) from the public Binance archive; order book by second (`python -m common.download_orderbook`) from the public Bybit archive; L2 order book via the prod warehouse API / anonymous S3 (collector live since 2026-06-01) or CryptoHFTData for deep history — see `docs/data_sources.md`.

---

## Shared Conventions

- **Data path:** `MARKETGLOT_DATA`, default `data/` in the repository root; `data.data_dir` in a config overrides it
- **Shared code:** `common/` (data paths, download of candles, order flow, book depth and open interest, device choice, class weights, backtest)
- **Install and tests:** one `pyproject.toml` and one `pytest` run in the root
- **Device:** MPS, CUDA or CPU, chosen automatically; float32
- **Framework:** PyTorch >= 2.1
- **Format:** parquet files, monthly `YYYY-MM.parquet`
- **Python:** >= 3.11
- **Git:** single consolidated monorepo (see [README.md](README.md)); most projects are code-complete and unit-tested but not meaningfully trained yet
