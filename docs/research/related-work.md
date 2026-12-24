# Related work: papers and tools, December 2026

What others found on the questions this project asks, and which ready tools to use instead of writing our own.
Collected on 2026-12-24 for the [audit](audit-2026-12.md).

## What the papers agree on

1. **Better data and a simple model beat a bigger network.** Boosted trees and tiny networks match or beat models a
   hundred times larger.
2. **Hourly direction from candles is close to a coin flip,** and small edges vanish after costs.
3. **Volatility is where models help,** if the target does not leak what is already known.
4. **Order flow and event history add signal** that candles do not have.
5. **Many good results are leaks.** Look-ahead filters, normalization on the whole dataset and unlagged conditions all looked
   like progress.

## Papers read

Ten papers were read beyond the abstract. "Part" means that some sections were skipped.

| Paper | What it shows | For marketglot |
|---|---|---|
| [2506.05764](https://arxiv.org/abs/2506.05764) Better Inputs Matter More Than Stacking Another Hidden Layer | On Bybit BTC order book data, logistic regression, boosted trees and deep networks are within a few points of each other. One day of data, no costs. Its best filter uses a centered window, so as written it sees 1 s ahead (our reading) | Project 4 starts with a cheap model |
| [2502.15757](https://arxiv.org/abs/2502.15757) TLOB | A plain MLP beats earlier deep models, attention helps at longer horizons. With a label threshold equal to the spread, F1 falls. No backtest | Reference model for project 4 |
| [2610.02917](https://arxiv.org/abs/2610.02917) Event History Over Scale | A transformer with 7,203 parameters on raw order events beats TLOB with 1.2 million in most settings. Needs order-level (L3) data | Try event history before a wider model |
| [2508.02739](https://arxiv.org/abs/2508.02739) Kronos | Foundation model on 12 billion candles. Its crypto price-forecast IC is 0.021 to 0.025, the same order as our LightGBM (0.021, not directly comparable). The trading test is long-only Chinese stocks | No reason to finetune it for BTC direction |
| [2511.18578](https://arxiv.org/abs/2511.18578) Re(Visiting) Time Series Foundation Models in Finance (part) | CatBoost beats zero-shot and finetuned foundation models on daily stock returns. At 20 bps costs the best Sharpe is 0.06, at 40 bps all are negative | Boosted trees stand next to every large model |
| [2608.27734](https://arxiv.org/abs/2608.27734) What Survives Honest Evaluation? | A planted look-ahead strategy with Sharpe 35 passes the Deflated Sharpe test. The best of 102 trials falls from 1.69 to 0.18 out of sample | Leak checks and a trial ledger, both |
| [2612.08821](https://arxiv.org/abs/2612.08821) Auditing Expert Specialisation in a Financial MoE | Experts look specialized until conditions are strictly lagged: the effect falls from 1.098 to 1.005, where 1 is none | Controls for any claim about project 6 |
| [2608.12251](https://arxiv.org/abs/2608.12251) Regime-Gated Residual MoE for Volatility (part) | A frozen base with small residual experts reaches IC 0.547, HAR 0.532. A standard MoE collapses in 24 of 30 runs | If project 6 returns: this design, volatility target |
| [2503.09988](https://arxiv.org/abs/2503.09988) Label Unbalance in High-frequency Trading | With a label as large as the fee, class weights are enough. Normalizing on the whole dataset looked like a gain | Fee-sized labels, weights we already have |
| [2502.07071](https://arxiv.org/abs/2502.07071) TRADES (part) | A diffusion model generates realistic order flow for two stocks with 17 training days. Needs L3 data, promises no profit | Use its code instead of building project 7 |

## Papers known by abstract only

**Direction and returns**

- [2612.18797](https://arxiv.org/abs/2612.18797): 20 learners on the next-day direction of Bitcoin, purged walk-forward. The best AUC of 0.539
  falls to 0.503 out of sample. The same features do better at 1 and 4 hours (0.54 to 0.56). Funding and
  open interest add nothing.
- [2605.17724](https://arxiv.org/abs/2605.17724): LSTM and boosted trees on index futures, 944 days, no significant edge over the base rate.
- [2606.27670](https://arxiv.org/abs/2606.27670): doubts that price-only time-series models work for crypto and links assets in a graph.
- [2606.00071](https://arxiv.org/abs/2606.00071): review of Bitcoin forecasts. Daily predictability does not carry over to hours.
- [2603.01820](https://arxiv.org/abs/2603.01820): 16 architectures on 15 years of daily futures. Generic transformers lose to a simple AR(1).
- [2504.02249](https://arxiv.org/abs/2504.02249): a small LSTM on raw candles equals XGBoost with indicators on Korean stocks.
- [2609.04917](https://arxiv.org/abs/2609.04917): review of AI in stocks and crypto. Thin evidence of lasting net profit.

**Volatility**

- [2607.17555](https://arxiv.org/abs/2607.17555): in a popular "extreme event" target, 81 to 85% of positive labels are known in advance. Without the leak,
  no model beats GARCH on 12 days. On two years of Binance one-minute data, XGBoost with order flow beats it by 7 to 11%.

**Foundation models**

- [2606.27100](https://arxiv.org/abs/2606.27100): pretrained models win 8 of 10 tasks on five US stocks. That does not imply a profit.
- [2608.03259](https://arxiv.org/abs/2608.03259): 43 models on 116,897 financial series. The ranking differs from general benchmarks (r = 0.43).
- [2609.20554](https://arxiv.org/abs/2609.20554): models trained on future data are not always more accurate, but the comparison is still invalid.
- [2609.25788](https://arxiv.org/abs/2609.25788): zero-shot models trade accuracy against calibration.
- [2609.34507](https://arxiv.org/abs/2609.34507): KiT, a diffusion transformer over candles. RankIC 0.057 for returns, 0.66 for volatility.
- [2611.09176](https://arxiv.org/abs/2611.09176): TailDART, 2.7 million parameters, matches much larger models.

**Order book**

- [2612.30442](https://arxiv.org/abs/2612.30442): LOBRE. No tuned end-to-end network reached boosted trees on 28 hand-made features; a pretrained encoder did.
- [2612.31148](https://arxiv.org/abs/2612.31148): three architectures compared with DeepLOB on the FI-2010 dataset.
- [2610.20104](https://arxiv.org/abs/2610.20104): what order flow foundation models learn, tested on synthetic flow.
- [2610.25495](https://arxiv.org/abs/2610.25495), [2610.21081](https://arxiv.org/abs/2610.21081), [2608.13096](https://arxiv.org/abs/2608.13096), [2509.05107](https://arxiv.org/abs/2509.05107): diffusion and flow models that forecast or
  generate the order book. The last one treats the book as an image, like the plan for project 7.

**Evaluation**

- [2209.05559](https://arxiv.org/abs/2209.05559): tests crypto trading agents for backtest overfitting as a hypothesis.
- [2610.07701](https://arxiv.org/abs/2610.07701): strict admission gates cut false discoveries, but only 1 to 7% of strategies pass.

## Tools

Stars, last push and license were read from GitHub on 2026-12-24.

| Tool | License | Stars | Last push | Verdict |
|---|---|---|---|---|
| [LightGBM](https://github.com/lightgbm-org/LightGBM) | MIT | 19,116 | 2026-12-23 | **Take.** Already used in `baselines/` |
| [purged-cross-validation](https://github.com/eslazarev/purged-cross-validation) | MIT | 71 | 2026-12-22 | Look. Its formula for the deflated Sharpe ratio is correct, but it is ten lines, so `common/trials.py` has its own, tested on the example of the paper |
| [hftbacktest](https://github.com/nkaz001/hftbacktest) | MIT | 5,266 | 2025-12-23 | **Take** when project 4 needs fills with queue and latency |
| [TLOB](https://github.com/LeonardoBerti00/TLOB) | MIT | 191 | 2026-02-24 | **Take** as the reference network for project 4 |
| [DeepMarket](https://github.com/LeonardoBerti00/DeepMarket) | MIT | 125 | 2026-11-26 | **Take** instead of building project 7, if a simulator is needed |
| [Kronos](https://github.com/shiyu-coder/Kronos) | MIT | 50,593 | 2026-04-13 | **Keep** as a reference, no finetuning |
| [event-history-over-scale](https://github.com/lassebaerlandstrand/event-history-over-scale) | MIT | 7 | 2026-10-02 | Look: tiny event transformer |
| [crypto-return-predictability](https://github.com/ITheClixs/crypto-return-predictability) | MIT | 4 | 2026-11-22 | Look: purged tests of BTC, ETH and SOL returns |
| [skfolio](https://github.com/skfolio/skfolio) | BSD-3-Clause | 2,810 | 2026-12-23 | Look: purged splits, portfolio level |
| [qlib](https://github.com/microsoft/qlib) | MIT | 51,379 | 2026-12-09 | Look: experiment records. Too large to adopt |
| [chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) | Apache-2.0 | 6,619 | 2026-12-22 | Look: only as a volatility reference |
| [timesfm](https://github.com/google-research/timesfm) | Apache-2.0 | 36,622 | 2026-12-17 | Look: same |
| [TabPFN](https://github.com/PriorLabs/TabPFN), [tabm](https://github.com/yandex-research/tabm), [xgboost](https://github.com/dmlc/xgboost) | Apache-2.0 | 8,663 / 1,159 / 29,174 | 2026-12 / 2026-11 / 2026-12 | Look: second opinion next to LightGBM. Newer TabPFN weights are non-commercial |
| [tardis-machine](https://github.com/tardis-dev/tardis-machine) | MPL-2.0 | 314 | 2026-12-23 | Look: replay of paid tick data |
| [nautilus_trader](https://github.com/nautechsystems/nautilus_trader) | LGPL-3.0 | 32,709 | 2026-12-24 | Later: only if something is ever traded |
| [cryptofeed](https://github.com/bmoscon/cryptofeed) | custom | 3,121 | 2026-12-23 | Skip: we have a collector. Read the license before any use |
| [vectorbt](https://github.com/polakowo/vectorbt) | custom | 10,282 | 2026-12-23 | Skip: our backtest is enough. Read the license before any use |
| [LOBFrame](https://github.com/FinancialComputingUCL/LOBFrame) | none | 274 | 2026-11-17 | Skip the code: no license. The paper can be read |
| [lob_bench](https://github.com/peernagy/lob_bench) | none | 54 | 2026-01-27 | Skip the code: no license |
| [lob-deep-learning](https://github.com/Jeonghwan-Cheon/lob-deep-learning) | none | 164 | 2022-12-11 | Skip: no license, not maintained |
| [Label-Unbalance-in-High-Frequency-Trading](https://github.com/RS2002/Label-Unbalance-in-High-Frequency-Trading) | none | | 2025-03-20 | Skip: no license |
| [freqtrade](https://github.com/freqtrade/freqtrade) | GPL-3.0 | 58,260 | 2026-12-23 | Skip: GPL does not fit an MIT repository |
| [backtesting.py](https://github.com/kernc/backtesting.py) | AGPL-3.0 | 9,468 | 2026-08-05 | Skip: AGPL |
| [mlfinlab](https://github.com/hudson-and-thames/mlfinlab) | custom | 4,993 | 2023-10-02 | Skip: proprietary license agreement, not updated since 2023 |

## Free data

All of it is in the public [Binance archive](https://data.binance.vision/?prefix=data/futures/um/daily/) for BTCUSDT futures.
The first three are now used in [`baselines/`](../../baselines/README.md).

| Dataset | From | What it adds |
|---|---|---|
| `aggTrades` | 2019-12-31 | Every aggregated trade with the aggressor side (`is_buyer_maker`). Order flow for `baselines/`, real footprints for project 9 |
| `bookDepth` | 2023-01-01 | Order book volume within 1 to 5% of the price, about twice a minute |
| `metrics` | 2020-09-01 | Open interest, long/short ratios and taker volume ratio, every 5 minutes |
| `fundingRate` (monthly folder) | 2020-01 | Funding |
| `bookTicker` | 2023-05-16 to 2024-03-30 | Best bid and ask. The archive stops there |

`aggTrades` came first: papers point to order flow, and the first one listed under "Direction and returns" found nothing in
funding and open interest. Our test agrees for trading: book depth and open interest did not pass the rule either.
