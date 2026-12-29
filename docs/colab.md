# Colab- и Kaggle-ноутбуки

Готовые к запуску Jupyter-ноутбуки для **Google Colab** и **Kaggle**. Первая ячейка ставит пакет `marketglot` напрямую из GitHub (`%pip install -q "git+https://github.com/suenot/marketglot.git"`), после чего ноутбук импортирует датасеты, токенизаторы, модели, тренеры и бэктест прямо из установленного пакета — без дублирования исходного кода в ячейках.

## Имена файлов

| Проект | Среда | Путь к ноутбуку |
|--------|-------|-----------------|
| token_first_transformer | Colab | `token_first_transformer/token_first_transformer.ipynb` |
| indicator_tokenizer | Colab | `indicator_tokenizer/indicator_tokenizer.ipynb` |
| late_fusion_agent | Colab | `late_fusion_agent/late_fusion_agent.ipynb` |
| multimodal_encoder | Colab | `multimodal_encoder/multimodal_encoder.ipynb` |
| moe_trading_agent | Colab | `moe_trading_agent/moe_trading_agent.ipynb` |
| late_fusion_agent | Kaggle | `kaggle_notebooks/late_fusion_agent/late_fusion_agent.ipynb` |
| orderbook_encoder | Kaggle | `kaggle_notebooks/orderbook_encoder/orderbook_encoder.ipynb` |

Имя файла совпадает с именем проекта, чтобы в Google Drive и Kaggle не путать ноутбуки разных проектов.

## Среда выполнения

1. **Colab:** `Runtime → Change runtime type → T4 GPU` (для `indicator_tokenizer` достаточно CPU).
2. **Kaggle:** GPU T4 / P100 и включенный **Internet** (чтобы сработал `%pip install` из GitHub).
3. TPU в этом репо **не** поддержан из коробки (нужен `torch_xla` и переработка цикла обучения).
4. **Run all** — ноутбуки рассчитаны на сквозной проход на синтетических данных без внешних датасетов и монтирования Drive.

## Данные

### Режим по умолчанию (mock)

В конфиг-ячейке Colab-ноутбуков и `kaggle_notebooks/late_fusion_agent`: `USE_MOCK_DATA = True`. Генерируется синтетический OHLCV (геометрическое броуновское движение с минутными `timestamp`) под ожидаемую раскладку `DATA_DIR/<SYMBOL>/klines_1m/YYYY-MM.parquet`.

В `kaggle_notebooks/orderbook_encoder/orderbook_encoder.ipynb` ноутбук автоматически использует прикрепленный Kaggle-датасет `.npz` из `/kaggle/input`, если он есть, а иначе переключается на `USE_MOCK_DATA = True` и генерирует синтетические `.npz`-файлы.

**Ожидаемое качество на mock:** слабое; метрики и PnL не интерпретируйте как «рынок».

### Реальные данные (Google Drive / Kaggle)

1. Установите `USE_MOCK_DATA = False` в конфиг-ячейке.
2. В Colab вызов `drive.mount("/content/drive")` уже есть в ветке `USE_MOCK_DATA = False`; укажите `DATA_DIR`, например `/content/drive/MyDrive/trading_data`.
3. Структура свечей: `<DATA_DIR>/BTCUSDT/klines_1m/2024-01.parquet` и т.д. (обязательны колонки `timestamp`, `open`, `high`, `low`, `close`, `volume`).
4. При необходимости расширьте `train_months` / `val_months` / `test_months` в `CFG["data"]`.

## Артефакты после прогона

В конце каждого Colab-ноутбука — ячейка **сохранения** в `ARTIFACTS_ROOT` (таймстамп `run_YYYYMMDD_HHMMSS`).

- Если **Google Drive смонтирован** (через `USE_MOCK_DATA = False` или ручной `drive.mount` до сохранения): по умолчанию  
  `My Drive/w_training/<project_name>/run_<...>/`
- Если Drive **не** смонтирован:  
  `/content/artifacts/<project_name>/` (эфемерно, пропадет при остановке рантайма).
- В Kaggle-ноутбуках артефакты пишутся в `/kaggle/working/artifacts/...`.

### Что обычно внутри `run_*/`

| Содержимое | Назначение |
|------------|------------|
| `checkpoints/*.pt` | Веса (`torch.load(..., weights_only=True)`) |
| `tokenizers/` | `delta_params.json`, `volatility.npy`, `volume.npy`, папка `indicators/*.npy` |
| `config.json` | Полный словарь `CFG` |
| `train_metrics.json` | Метрики по эпохам (`token_first_transformer`) |
| `test_metrics.json` | `classification_report` (dict) + confusion matrix |
| `backtest.json` | PnL, Sharpe, просадка, win rate, число сделок (`token_first_transformer`, `late_fusion_agent`, `multimodal_encoder`, `moe_trading_agent`) |
| `predictions.npz` | Массивы предсказаний и меток на тесте |
| `boundaries/` | Копия `BOUNDARIES_DIR` у `indicator_tokenizer` |

Режим inference в коде: PyTorch-метод `train` с `mode=False` (эквивалент eval-режима).

## Как залить ноутбук в Colab

- **File → Upload notebook** в [colab.research.google.com](https://colab.research.google.com)
- Либо положить `.ipynb` в **Google Drive** и **Open with → Colaboratory**
- Либо **GitHub**:  
  `https://colab.research.google.com/github/suenot/marketglot/blob/main/<path>.ipynb`

## Проверка ноутбуков локально

Поскольку ноутбуки импортируют пакет `marketglot` напрямую, пересборка при правках исходного кода больше не нужна. Проверить все ноутбуки на синтетических данных в активном venv можно смоук-скриптами:

```bash
python3 tasks/_smoke_test_notebook.py
python3 tasks/_smoke_test_all.py
```

## Безопасность

- Не коммитьте **`/.env` с секретами**; в репозитории допустим **`.env.example`**.
