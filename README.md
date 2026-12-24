# marketglot — Polyglot Neural Models for the Market

> A collection of small neural-network models that learn to read
> the market through different **modalities** — candlestick token streams,
> technical-indicator tokens, and L2 order-book microstructure — and predict
> short-horizon price direction (**UP / FLAT / DOWN**).

**See it work: [marketglot.marketmaker.cc](https://marketglot.marketmaker.cc)**. How a minute of trading becomes tokens, a game against the network, and what fees do to every strategy.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.1-ee4c2c.svg)](https://pytorch.org/)
[![Status: Research](https://img.shields.io/badge/status-research-orange.svg)](#-project-status)

---

## What is this?

**marketglot** is a **research monorepo**. Each project directory explores one
architectural idea for turning raw market data into a directional trading signal.
The projects are installed and tested together and share the data format, the
3-class target and the backtest; each one is trained on its own.

The guiding idea: treat the market as a **language**. Discretize price deltas,
volatility, volume, and indicators into tokens — a "market vocabulary" — and let
sequence models (transformers, MoE, late/early fusion) learn the grammar. A
parallel track learns directly from the **L2 order book** to capture
microstructure that candles throw away.

> ⚠️ **This is exploratory research code, not financial advice and not a
> production trading system.** Most models are code-complete and unit-tested but
> **not meaningfully trained** — see [Project status](#-project-status).

---

## Architecture at a glance

```
            ┌─────────────────────────┐
 candles ──▶│ token_first_transformer  │──┐
            └─────────────────────────┘  │
            ┌─────────────────────────┐  ├─▶ multimodal_encoder ─▶ moe_trading_agent
indicators▶ │   indicator_tokenizer    │──┤
            └─────────────────────────┘  ├─▶ late_fusion_agent
            ┌─────────────────────────┐  │
footprints▶ │    footprint_encoder     │──┘   (new 4th modality)
            └─────────────────────────┘

            ┌─────────────────────────┐
order book▶ │    orderbook_encoder     │──▶ diffusion_orderbook ─▶ transformer_diffusion_fusion
            └─────────────────────────┘      (diffusion decoder)            ▲
                                          token_first_transformer ─────────┘
```

The diffusion track (projects 7–8) is informed by recent **diffusion language
models** (Gemini Diffusion, LLaDA) and **diffusion-for-LOB** research — parallel
denoising instead of autoregression, for higher local throughput. See
[`docs/research/diffusion-llms.md`](docs/research/diffusion-llms.md).

---

## The projects

| # | Project | Idea | Status |
|---|---------|------|--------|
| 1 | [`token_first_transformer`](token_first_transformer/) | Discretize price deltas / vol / volume into tokens, train a small transformer classifier | ✅ Code complete · first held-out trading result negative |
| 2 | [`indicator_tokenizer`](indicator_tokenizer/) | Quantile-bucketize technical indicators (RSI, MACD, BB %B, ATR, VR, PVS) into per-indicator vocabularies | ✅ Code complete · boundaries fitted |
| 3 | [`late_fusion_agent`](late_fusion_agent/) | Train one model per modality, fuse their logits with a lightweight meta-model | ✅ Code complete |
| 4 | [`orderbook_encoder`](orderbook_encoder/) | Reconstruct the L2 book from warehouse snapshots+deltas, encode top-20 levels with a deep MLP → 64-dim embedding | ✅ Code complete · pipeline checked on real data |
| 5 | [`multimodal_encoder`](multimodal_encoder/) | One end-to-end transformer over candle **and** indicator tokens via separate encoders + fusion | ✅ Code complete |
| 6 | [`moe_trading_agent`](moe_trading_agent/) | Mixture-of-Experts transformer with sparse top-k routing and load-balancing loss | ✅ Code complete |
| 7 | [`diffusion_orderbook`](diffusion_orderbook/) | Diffusion model over order-book microstructure, conditioned on price-action context; inpainting-based forecasting | 📐 Design ([SPEC](diffusion_orderbook/SPEC.md)) |
| 8 | [`transformer_diffusion_fusion`](transformer_diffusion_fusion/) | Transformer context + diffusion decoder + decision head (most complex) | 📐 Design ([SPEC](transformer_diffusion_fusion/SPEC.md)) |
| 9 | [`footprint_encoder`](footprint_encoder/) | Footprint / cluster-chart modality — volume-at-price per bar split by aggressor side (buy/sell), encoded over a bar sequence | 📐 Design ([SPEC](footprint_encoder/SPEC.md)) |

**The bar for all of them** is [`baselines`](baselines/): LightGBM and linear models on the same
candles, tested walk-forward over two years. They find no direction edge after costs, and neither order
flow from 20 GB of Binance trades nor book depth and open interest changes that. They do predict the volatility of the next hour
(R² 0.76 against 0.71 for the standard HAR model), and order flow makes that forecast slightly better.
What follows from that is in the [audit](docs/research/audit-2026-12.md) and the [roadmap](projects.md#roadmap).

Full per-project descriptions and the dependency graph live in
[`projects.md`](projects.md). The diffusion direction is written up in
[`docs/research/diffusion-llms.md`](docs/research/diffusion-llms.md).

---

## Repository layout

```
marketglot/
├── README.md                  ← you are here
├── projects.md                ← detailed catalog of all 9 projects + status table
├── LICENSE                    ← MIT
├── docs/                      ← deeper documentation (RU): data sources, Colab, workflow
│   ├── README.md
│   ├── data_sources.md
│   ├── repository.md
│   ├── colab.md
│   ├── training_workflow.md
│   ├── research/             ← research notes (EN), e.g. diffusion-llms.md
│   └── superpowers/           ← archive: design specs & plans of April 2026
├── kaggle_notebooks/          ← Kaggle kernel metadata + generated notebooks
├── tasks/                     ← notebook generators & smoke-test scripts
│
├── pyproject.toml             ← one install, one version, one test run for everything
├── common/                    ← shared code: data paths, candle and trade download, device, backtest, trial ledger
├── baselines/                 ← cheap models, walk-forward: is there a signal after costs? Every try is in trials.jsonl
│
├── token_first_transformer/   ┐
├── indicator_tokenizer/       │
├── late_fusion_agent/         │ implemented projects, one per directory
├── orderbook_encoder/         │ (code · configs · tests · notebook)
├── multimodal_encoder/        │
├── moe_trading_agent/         ┘
│
├── diffusion_orderbook/       ┐
├── transformer_diffusion_fusion/ │ design stage — SPEC.md + README.md only (no code yet)
├── footprint_encoder/         ┘
│
└── kronos_baseline/           ← runnable baseline: external Kronos → 3-class signal
```

Each project directory follows the same shape:

```
<project>/
├── README.md                  ← what it does, how to run
├── configs/                   ← YAML hyperparameters
├── dataset/  models/  training/ (or scripts/)   ← source modules
├── tests/                     ← pytest suite
└── <project>.ipynb            ← self-contained Colab/Kaggle notebook (where present)
```

---

## Data sources

| Modality | Source | Notes |
|----------|--------|-------|
| OHLCV klines (1m) | Public Binance archive, `python -m common.download_klines` | `<SYMBOL>/klines_1m/YYYY-MM.parquet` in `MARKETGLOT_DATA` (default `data/`), checked against the published SHA-256. |
| L2 order book | Prod warehouse API — `warehouse.marketmaker.cc` (anonymous S3) | Hourly snapshot + delta parquet; live collector since **2026-06-01**. Deep history via [CryptoHFTData](https://cryptohftdata.com). |
| Order flow (1m) | Public Binance archive of trades, `python -m common.download_flow` | `<SYMBOL>/flow_1m/YYYY-MM.parquet`: buyers and sellers by trade size, volume by price, volatility inside the minute. Three years of BTCUSDT read about 20 GB and keep about 0.3 GB. |
| Book depth, open interest | Public Binance archive, `python -m common.download_daily` | `<SYMBOL>/book_depth/` (volume within 1 to 5% of the price, twice a minute) and `<SYMBOL>/metrics/` (open interest and long/short ratios every 5 minutes). About 0.6 GB for three years of BTCUSDT; the gaps are listed in the docs. |
| Order book (1s) | Public Bybit archive, `python -m common.download_orderbook` | `<SYMBOL>/book_1s/YYYY-MM-DD.parquet`: ten best levels, volume within 0.5 to 8 bps, order flow, added and removed orders. Goes back to 2023. A day is 0.1 to 0.9 GB to download and about 11 MB on disk. |
| Trades | Warehouse `{SYMBOL}/trades/*.parquet` (S3 / server) | Schema `timestamp_ms, price, qty` — **no aggressor side**, sparse. For the aggressor side use the order flow above. |

Raw data, downloaded datasets, checkpoints, and training artifacts are **not
committed** (see [`.gitignore`](.gitignore)) — every project re-fetches or
regenerates them through its own scripts. The notebooks fall back to **synthetic
data** so they run out-of-the-box without any external dependency. See
[`docs/data_sources.md`](docs/data_sources.md) for details.

---

## Quickstart

One install covers every project:

```bash
uv venv && uv pip install -e ".[dev]"    # or: python3 -m venv .venv, then pip install -e ".[dev]"
source .venv/bin/activate
pytest                                   # all projects, offline, synthetic data
```

Download candles, then train and backtest from a project folder:

```bash
python -m common.download_klines --symbol BTCUSDT --start 2023-02 --end 2026-02

cd token_first_transformer
python scripts/train.py    --config configs/default.yaml
python scripts/backtest.py --config configs/default.yaml --checkpoint checkpoints/best.pt
```

Check what a cheap model gets from the same candles, in about two minutes:

```bash
uv pip install -e ".[baselines]"
python -m baselines.walk_forward          # from the repository root
```

Candles go to `data/` in the repository root. Set `MARKETGLOT_DATA` to keep them elsewhere.
The order book project has its own data steps, see its [README](orderbook_encoder/README.md).

Conventions shared across projects: **PyTorch ≥ 2.1**, **Python ≥ 3.11**,
device **MPS / CUDA / CPU** (auto), float32, parquet inputs.

### Notebooks

Self-contained notebooks (code inlined, synthetic-data fallback) are provided for
the token/indicator/fusion/MoE projects and can be run on **Google Colab** or
**Kaggle** with zero local setup. Rebuild them from source with:

```bash
python3 tasks/_build_all_notebooks.py
```

See [`docs/colab.md`](docs/colab.md) and [`kaggle_notebooks/`](kaggle_notebooks/).

---

## 🧪 Project status

This is **active research**, and honesty matters more than a green badge:

- **Code & tests:** all six implemented projects are code-complete, and their tests run
  in CI on every change.
- **Training:** only `token_first_transformer` is trained on real history (BTCUSDT,
  29 months), and its backtest loses money after costs. `orderbook_encoder` had a smoke
  run on one real day, `late_fusion_agent` one on synthetic data. The other models are
  **not trained**.
- **Not production:** no live trading, no validated edge, no risk management.

Treat results and architectures here as **experiments to learn from**, not
strategies to deploy.

---

## Documentation

- [`projects.md`](projects.md) — detailed catalog of all nine projects, and the [roadmap](projects.md#roadmap)
- [`docs/research/audit-2026-12.md`](docs/research/audit-2026-12.md) — audit: results, bugs found and fixed, rules
- [`docs/research/related-work.md`](docs/research/related-work.md) — papers and open source tools, with licenses
- [`docs/research/diffusion-llms.md`](docs/research/diffusion-llms.md) — diffusion LMs & diffusion-for-markets (the diffusion direction)
- [`docs/research/kronos.md`](docs/research/kronos.md) — analysis of Kronos (candles-as-language foundation model) & what to adopt
- [`baselines/`](baselines/) — cheap models on candles, order flow, book depth and open interest, method and results
- [`kronos_baseline/`](kronos_baseline/) — runnable baseline wrapping Kronos into a marketglot 3-class signal
- [`docs/data_sources.md`](docs/data_sources.md) — where the data comes from
- [`docs/repository.md`](docs/repository.md) — repository map (RU)
- [`docs/training_workflow.md`](docs/training_workflow.md) — recommended experiment order (RU)
- [`docs/colab.md`](docs/colab.md) — running the notebooks (RU)
- [`docs/superpowers/`](docs/superpowers/) — archive of design specs & plans

---

## License

[MIT](LICENSE) © 2026 Eugen Soloviov
