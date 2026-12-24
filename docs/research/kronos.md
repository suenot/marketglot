# Research: Kronos — and what marketglot can adopt

> **Kronos** (shiyu-coder/Kronos, AAAI 2026, MIT) is the first open-source
> *foundation model* for the "language of financial markets": it tokenizes
> continuous OHLCV candles into **hierarchical discrete tokens** with a learned
> quantizer, then trains a decoder-only autoregressive Transformer to predict the
> next candle — pre-trained on **>12B K-lines from 45 exchanges**.

This is the same thesis as marketglot's `token_first_transformer` ("candles =
language"), executed at foundation-model scale with several ideas worth adopting.

- Paper: arXiv:2508.02739 · Code: <https://github.com/shiyu-coder/Kronos> ·
  Weights: <https://huggingface.co/NeoQuasar>

> **Update 2026-12-24:** the result below is not statistically significant, and a finetune is not planned.
> See the [audit](audit-2026-12.md) and the [roadmap](../../projects.md#roadmap).

## ✅ Verified locally (2026-06-13)

Cloned and run on this machine (Apple Silicon, torch 2.12, MPS), outside the
marketglot repo at `../../Kronos`:

- **Regression test passes** — `Kronos-small` + `Kronos-Tokenizer-base` reproduce
  the repo's reference output exactly (max rel-diff ~1e-7, ctx 512 & 256), CPU, ~28 s.
- **Ran on our own data** — BTCUSDT `klines_1m` (one-minute candles),
  lookback 400 → forecast 60 candles, `sample_count=5` on MPS in ~12 s. Mapped to
  marketglot's objective (60-candle horizon, ±0.15%): on that single window it
  predicted DOWN vs actual UP (close MAE ≈ 436 on ~70k price). One window is a
  smoke test, not an evaluation — but the **pipeline runs on our data end-to-end**.

Reproduce: see [How to run](#how-to-run-locally) below.

---

## Evaluation on our data (zero-shot, 2026-06-13)

Objective benchmark via `kronos_baseline/scripts/evaluate.py` — **480 windows ×
12 symbols** (BTC/ETH/SOL/XRP/BNB/DOGE/ADA/AVAX/LINK/LTC/TRX/DOT), evenly spaced
over 8 months of `klines_1m` (the exact months were not recorded). Kronos-small, lookback 400,
**horizon 60 candles**, ±0.15% deadband, `sample_count=5`. Zero-shot (no finetune).

| Metric | Kronos | Naive baseline | Verdict |
|---|---|---|---|
| 3-class accuracy (DOWN/FLAT/UP) | **0.415** | 0.379 (most-frequent) | lift only **+0.035** |
| Directional acc (non-flat, n=288) | **0.583** | 0.537 (majority UP/DOWN) | lift **+0.046** |
| Forecast MAE, % of price | **0.544** | 0.285 (persistence) | **worse** |

Class balance was DOWN 0.33 / FLAT 0.29 / UP 0.38; per-symbol accuracy ranged
0.30–0.50. The model rarely predicts FLAT correctly (31/141) and leans UP.

**Shorter horizons don't help** (zero-shot sweep, 200 windows × 8 symbols):
directional accuracy was 0.47 at h=5 (±0.05%) and 0.38 at h=15 (±0.08%) — at or
below a coin flip, worse than h=60. Shortening the
horizon does not produce an edge.

**Honest read:** zero-shot Kronos shows **no significant edge** on crypto 1m at a
60-minute horizon. Directional accuracy of 58.3% against 53.7% on 288 windows gives
p = 0.064 (one-sided binomial test). The 12 symbols move together, so the windows are not
independent: if every four count as one, p = 0.22. The 3-class lift is 1.6 standard errors.
The point forecast is worse than "price doesn't move". Not usable as a signal.

Missing crypto data does not explain it: the paper lists crypto and perpetual swaps in the
pretraining set, with extra sampling weight. Pretraining ends in June 2024, so our windows
are probably outside it.

---

## Finetune on Apple GPU (MPS, 2026-06-13)

Kronos's `finetune_csv` pipeline selects **CUDA-or-CPU only** — on a Mac that means
CPU, which is pointless when an Apple GPU is available. There are **no CUDA-only ops**
in its train loops (no AMP/GradScaler/`.cuda()`; DDP is off for a single process),
so `kronos_baseline/finetune/run_finetune_mps.py` reuses its `SequentialTrainer`
unchanged and just **forces `device = mps`** (with `PYTORCH_ENABLE_MPS_FALLBACK=1`).

**Verified:** predictor finetune of Kronos-small on BTCUSDT 1m ran on `Device: mps`,
loss decreasing — training really uses the GPU. Throughput ≈ **42 samples/s** on
MPS (batch 16 ≈ 2.5 steps/s; batch 32 ≈ 1.3 steps/s). Tokenizer finetune is opt-in
(its BSQ entropy uses `scatter_reduce`/`multinomial`, riskier on MPS); the pretrained
tokenizer is reused. See [`kronos_baseline/finetune/`](../../kronos_baseline/finetune/).

**Incremental finetune:** a full 12-month epoch is ~3 h on MPS, and the upstream
loop only checkpoints at epoch end — so we train in **short ~30-min epochs with
auto-resume** (each run continues from the last `best_model`). See
`kronos_baseline/finetune/` (≈55-day slice ≈ one 30-min epoch). Honest
re-evaluation (out-of-symbol / out-of-time vs the zero-shot 0.583 directional)
once a finetuned checkpoint accumulates enough passes.

---

## How Kronos works (grounded in the code)

Two stages: a **tokenizer** (continuous candle → discrete tokens) and an
**autoregressive LM** (predict next token). Verified hyperparameters of the
released models:

| | d_model | layers | heads | ff | bits (s1/s2) | notes |
|---|---|---|---|---|---|---|
| Tokenizer-base | 256 | 4 enc + 4 dec | 4 | 512 | 10 / 10 | `d_in=6` (OHLC+vol+amount), group_size 4 |
| Kronos-small | 512 | 8 | 8 | 1024 | 10 / 10 | learnable temporal emb |

### 1. BSQ tokenizer (`model/kronos.py`, `model/module.py`)

A Transformer **VQ-VAE** whose quantizer is a **Binary Spherical Quantizer**
(BSQ, arXiv:2406.07548):

1. Encoder Transformer maps the candle vector → `z ∈ R^20`.
2. **Project to the unit sphere**: `z = F.normalize(z)`.
3. **Sign-quantize each dim to ±1** with a straight-through estimator
   (`z + (zhat - z).detach()`). 20 bits ⇒ a code in a space of `2^20 ≈ 1.05M`.
   This is **lookup-free quantization** — the token *index* is computed from the
   bits (`Σ bit·2^k`), there is **no codebook embedding table** to collapse.
4. **Entropy regularization**: per-sample entropy (push codes to be confident) and
   codebook entropy (push global usage up) + a commit loss — keeps the code space
   well-used without a learned codebook.
5. **Hierarchy by bit-split**: the 20 bits split into **s1 (coarse, 10 bits)** and
   **s2 (fine, 10 bits)** → two token ids. The decoder is trained to reconstruct
   the candle from **s1 alone** (`z_pre`) *and* from the full code (`z`), so the
   coarse token already carries a usable approximation.

Net effect: one continuous OHLCV candle → **two discrete tokens** (coarse +
fine), jointly encoding all features (unlike marketglot's *independent*
per-feature quantile buckets).

### 2. Autoregressive LM with hierarchical dual head

- **Vocabulary factorization** (`HierarchicalEmbedding`): instead of one
  `2^20`-row table, two small tables `emb_s1 (1024×d)` + `emb_s2 (1024×d)`,
  concatenated → `fusion_proj`. Two 1024 tables ≪ one 1.05M table.
- **Calendar features** (`TemporalEmbedding`): minute/hour/weekday/day/month
  embeddings added to each token — cheap intraday/weekly seasonality.
- **Decoder-only Transformer**: RMSNorm + **RoPE** + **SwiGLU** FFN, causal SDPA.
- **Hierarchical decoding within each step** (`DualHead` + `DependencyAwareLayer`):
  1. predict **s1** (coarse "scenario": up/down, rough magnitude);
  2. sample s1, embed it, and **cross-attend** (sibling-as-query over hidden
     states) to condition the **s2** head — predict fine detail **given** s1.
  "First the scenario, then the details."

### 3. Inference (`KronosPredictor`, `auto_regressive_inference`)

- **Local-window normalization**: per-series z-score over the lookback window,
  clipped to ±5; de-normalized after — adapts to each instrument's scale.
- **Two-stage sampling** per step: sample s1 (temperature `T`, top-k/top-p), then
  s2 | s1; append to a rolling `max_context` buffer.
- **Monte-Carlo paths**: replicate the context `sample_count` times, generate that
  many stochastic futures, decode to candles, **average** → smoother forecast and
  a usable predictive distribution.

---

## What marketglot can adopt

Prioritized, mapped to specific projects:

| # | Idea from Kronos | Adopt into | Payoff |
|---|---|---|---|
| 1 | **Learned BSQ tokenizer** (joint OHLCV, lookup-free, hierarchical) | `token_first_transformer`, `indicator_tokenizer`, even `footprint`/`orderbook` | Replaces hand-crafted per-feature quantile buckets with a learned joint tokenizer; no codebook collapse |
| 2 | **Pre-trained foundation model + finetune** | new `kronos_adapter` project / baseline | Sidesteps marketglot's data scarcity — most projects are untrained; Kronos is pre-trained on 12B candles, MIT |
| 3 | **Hierarchical coarse→fine dual head** | `token_first_transformer`, `multimodal`, `moe`, diffusion heads | Small factorized vocab + "direction first, magnitude second" matches our UP/FLAT/DOWN then size |
| 4 | **Modern blocks: RoPE + RMSNorm + SwiGLU** | every transformer in the repo | Strictly better than vanilla blocks, ~free |
| 5 | **Calendar/temporal embeddings** | all candle/footprint encoders | Cheap intraday & weekly seasonality we currently ignore |
| 6 | **Local-window normalization + clip** | any continuous-input encoder | Robust per-window scaling (we already do offsets/log1p in orderbook; unify it) |
| 7 | **Generative forecasting + MC sampling** | a generative track; derive 3-class + calibrated probs from sampled paths | Turns point-classification into a distribution; gives quantiles/uncertainty |

### How this ties into the diffusion direction
Kronos is **autoregressive** over its BSQ tokens. The BSQ token stream is exactly
what a **discrete/masked diffusion** decoder (the Gemini-Diffusion direction in
[`diffusion-llms.md`](diffusion-llms.md)) would denoise — so:

> **Kronos BSQ tokenizer + discrete-diffusion decoder = parallel (fast) candle
> forecasting.** Reuse Kronos's learned tokenizer; swap its AR head for a
> masked-diffusion head to forecast a block of future candle tokens in parallel.

This unifies both research threads: adopt Kronos's *tokenizer + hierarchy*, drive
it with a *diffusion* decoder for throughput.

---

## Suggested integration roadmap

*Written in June 2026. Steps 2 to 5 are on hold: the [roadmap](../../projects.md#roadmap) asks for a signal
from a cheap model first.*

1. **Baseline now (no training):** ✅ done — `kronos_baseline/` wraps
   `KronosPredictor` into a marketglot 3-class signal (forecast → UP/FLAT/DOWN with
   our horizon/threshold, MC paths → class probabilities). Run locally on BTCUSDT.
   Zero-shot benchmark on our data done (see [Evaluation](#evaluation-on-our-data-zero-shot-2026-06-13)):
   no significant edge.
2. **Borrow components:** add a shared transformer to `common/` with
   RoPE+RMSNorm+SwiGLU, calendar embeddings, and local-window norm; retrofit
   `token_first_transformer`.
3. **Learned tokenizer:** prototype a BSQ candle tokenizer (LFQ, s1/s2 split) as a
   drop-in alternative to the quantile tokenizers; evaluate downstream.
4. **Finetune Kronos** on our symbols — MPS launcher ready & smoke-verified on Apple
   GPU (see [Finetune on Apple GPU](#finetune-on-apple-gpu-mps-2026-06-13) and
   `kronos_baseline/finetune/`). Next: full finetune on BTCUSDT, then re-evaluate.
   Also consider Kronos embeddings as a modality into `late_fusion`/`multimodal`/`moe`.
5. **Diffusion fusion:** Kronos tokenizer → discrete-diffusion head (Track B) for
   fast parallel forecasting; feed into `transformer_diffusion_fusion`.

Caveat: Kronos models OHLCV(+amount),
**not** the L2 book or footprints — those remain marketglot-native modalities.

---

## How to run locally

```bash
# outside the marketglot repo
git clone --depth 1 https://github.com/shiyu-coder/Kronos.git
cd Kronos
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt pyarrow pytest

# 1) sanity: exact-reproduction regression test (downloads model from HF, CPU)
.venv/bin/python -m pytest tests/test_kronos_regression.py::test_kronos_predictor_regression -s

# 2) forecast on our BTCUSDT klines and map to UP/FLAT/DOWN
#    (scratch script lives in the Kronos clone: run_on_btc.py)
.venv/bin/python run_on_btc.py
```

*Compiled 2026-06-13 from the Kronos source at commit-depth-1 of `main`; numbers
verified on this machine. Re-verify against upstream before relying on them.*
