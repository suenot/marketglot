# Colab- и Kaggle-ноутбуки для проектов `marketglot`

**Актуальная пользовательская документация:** [docs/colab.md](../docs/colab.md), [docs/README.md](../docs/README.md).

## Как устроены ноутбуки

Ранее ноутбуки собирались генераторами (`_build_all_notebooks.py`, `_build_colab_notebook.py`, `adapt_for_kaggle.py`) с инлайнингом копий исходного кода. Теперь каждый ноутбук:

1. Устанавливает пакет `marketglot` из GitHub в первой ячейке (`%pip install -q "git+https://github.com/suenot/marketglot.git"`).
2. Импортирует актуальные модули пакета напрямую (`KlinesDataset`, `CandleIndicatorDataset`, `IndicatorTokenizer`, `PriceTransformer`, `IndicatorModel`, `MetaModel`, `MultimodalEncoder`, `MoETradingModel`, `OrderbookEncoder`, тренеры и `common.backtest` / `common.evaluation`).
3. Поддерживает синтетические данные (`USE_MOCK_DATA = True`) для сквозного запуска без внешних файлов и реальные данные (Google Drive / Kaggle Input) при `USE_MOCK_DATA = False`.

Скрипты пересборки удалены: изменения в коде пакета сразу доступны ноутбукам без ручной перегенерации.

## Покрытие ноутбуками

| # | Файл | Среда | Назначение |
|---|------|-------|------------|
| 1 | `token_first_transformer/token_first_transformer.ipynb` | Colab | `KlinesDataset` + `PriceTransformer` + `Trainer` + eval + backtest + save |
| 2 | `indicator_tokenizer/indicator_tokenizer.ipynb` | Colab | `CandleIndicatorDataset` + `IndicatorTokenizer` fit/save/reload + гистограммы + save |
| 3 | `late_fusion_agent/late_fusion_agent.ipynb` | Colab | `CandleIndicatorDataset` + `FusionTrainer` (Model A + B + Meta) + eval + backtest + save |
| 4 | `multimodal_encoder/multimodal_encoder.ipynb` | Colab | `CandleIndicatorDataset` + `MultimodalEncoder` + `Trainer` + eval + backtest + save |
| 5 | `moe_trading_agent/moe_trading_agent.ipynb` | Colab | `CandleIndicatorDataset` + `MoETradingModel` + `Trainer` + eval + backtest + save |
| 6 | `kaggle_notebooks/late_fusion_agent/late_fusion_agent.ipynb` | Kaggle | `CandleIndicatorDataset` + `FusionTrainer` + eval + backtest + save в `/kaggle/working` |
| 7 | `kaggle_notebooks/orderbook_encoder/orderbook_encoder.ipynb` | Kaggle | `orderbook_encoder.training.trainer.train` (реальный `/kaggle/input` или mock `.npz`) |

## Смоук-тесты

- `tasks/_smoke_test_notebook.py` — сквозной прогон `token_first_transformer/token_first_transformer.ipynb` на мини-синтетике.
- `tasks/_smoke_test_all.py` — сквозной прогон всех 7 ноутбуков (5 Colab + 2 Kaggle) в активном Python-окружении с установленным `marketglot`.

## Артефакты прогона (`ARTIFACTS_ROOT/run_<YYYYMMDD_HHMMSS>/`)

- `checkpoints/` — сохранённые веса (`best.pt`, `best_model.pt` или `model_a_best.pt` / `model_b_best.pt` / `meta_model.pt`).
- `tokenizers/` — `delta_params.json`, `volatility.npy`, `volume.npy`, а также `indicators/*.npy` (для проектов с `CandleIndicatorDataset`).
- `config.json` — полный словарь `CFG`.
- `train_metrics.json` — метрики по эпохам (`token_first_transformer`).
- `test_metrics.json` — `classification_report` + confusion matrix (в порядке классов `DOWN`, `FLAT`, `UP`).
- `backtest.json` — метрики бэктеста (`common.backtest.backtest_dataset`).
- `predictions.npz` — массивы `preds` и `labels`.
- `boundaries/` — копия `BOUNDARIES_DIR` (`indicator_tokenizer`).
