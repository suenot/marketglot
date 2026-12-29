# Карта репозитория

## Назначение

`marketglot` - один Python-пакет с исследовательскими проектами: каждый проект лежит в своей папке, общий код в `common/`. Проекты обучают классификаторы движения цены (UP / FLAT / DOWN) и готовят токенизаторы индикаторов. Данные описаны в [data_sources.md](data_sources.md); Colab-ноутбуки по умолчанию работают на синтетике.

Установка одна на весь репозиторий, из корня: `uv venv && uv pip install -e ".[dev]"`, проверка: `pytest`. Импорты пишутся полным именем: `from token_first_transformer.models.price_transformer import PriceTransformer`.

## Структура верхнего уровня

| Путь | Назначение |
|------|------------|
| `<project_name>/` | Код, конфиги, тесты, **Colab-ноутбук** `<project_name>.ipynb` |
| `common/` | Общий код: путь к данным, загрузка свечей и потока сделок, выбор устройства, веса классов, бэктест, журнал проверенных конфигураций |
| `baselines/` | Дешевые модели (LightGBM, линейные) на свечах, потоке сделок, глубине стакана и открытом интересе, проверка walk-forward: есть ли сигнал после издержек |
| `pyproject.toml` | Зависимости, версия и настройка тестов для всех проектов |
| `docs/` | Документация (этот раздел) и черновые планы/спеки |
| `tasks/` | Смоук-тесты ноутбуков, заметки по задачам |
| `projects.md` | Краткое резюме всех направлений и таблица статусов |

## Шесть учебных проектов (код + тесты)

| Проект | Суть | Colab-файл |
|--------|------|------------|
| `token_first_transformer` | Трансформер на токенах свечи (delta + vol + volume buckets) + бэктест | `token_first_transformer/token_first_transformer.ipynb` |
| `indicator_tokenizer` | Квантильные границы для индикаторов, сохранение `boundaries/` | `indicator_tokenizer/indicator_tokenizer.ipynb` |
| `late_fusion_agent` | Две отдельные модели (свечи + индикаторы) + meta-модель | `late_fusion_agent/late_fusion_agent.ipynb` |
| `multimodal_encoder` | Один end-to-end трансформер по свечам и индикаторам | `multimodal_encoder/multimodal_encoder.ipynb` |
| `moe_trading_agent` | MoE-трансформер, sparse top-k эксперты | `moe_trading_agent/moe_trading_agent.ipynb` |
| `orderbook_encoder` | L2-ордербук: загрузка с warehouse, реконструкция книги, MLP-энкодер | `kaggle_notebooks/orderbook_encoder/orderbook_encoder.ipynb` (Kaggle) |

Данные ордербука — через прод warehouse API / CryptoHFTData, см. [data_sources.md](data_sources.md).
**Не начаты:** `diffusion_orderbook`, `transformer_diffusion_fusion` (блокер по данным снят, см. [projects.md](../projects.md)).

## Зависимости между проектами

```text
common <- token_first_transformer <- indicator_tokenizer <- late_fusion_agent
                                                         <- multimodal_encoder
                                                         <- moe_trading_agent
common <- orderbook_encoder
common <- baselines
kronos_baseline (внешняя модель Kronos)
```

Стрелка показывает, чей код импортируется. `indicator_tokenizer` берет из первого проекта `BucketTokenizer` и `KlinesDataset`. Colab- и Kaggle-ноутбуки устанавливают `marketglot` из GitHub через `%pip install` и импортируют эти же модули напрямую.

## Конвенции

- **Данные:** `<MARKETGLOT_DATA>/<SYMBOL>/klines_1m/YYYY-MM.parquet`, рядом `flow_1m/` (поток сделок), `book_depth/` и `metrics/` (глубина стакана, открытый интерес).
- **Стек:** PyTorch, Python ≥ 3.11 (локально; в Colab — версия среды Google).
- **Конфиги:** YAML в репо; в ноутбуках — inline `CFG` в ячейке конфигурации.

Полная таблица тестов и статусов — в [projects.md](../projects.md).
