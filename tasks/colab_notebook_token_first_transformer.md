# Задача: Google Colab ноутбук для `token_first_transformer`

**Актуальная пользовательская документация:** [docs/colab.md](../docs/colab.md).

## Назначение

`token_first_transformer/token_first_transformer.ipynb` позволяет запустить обучение, оценку и бэктест `PriceTransformer` в Google Colab без загрузки локальных `.py`-файлов.

## Структура ноутбука

1. **Install:** `%pip install -q "git+https://github.com/suenot/marketglot.git"` и проверка `torch` / CUDA.
2. **Configuration & data paths:** `USE_MOCK_DATA`, `DATA_DIR`, `ARTIFACTS_ROOT`, `CFG` (структура совпадает с `token_first_transformer/configs/default.yaml`).
3. **Mock data generation:** генерация синтетических минутных OHLCV-файлов (`timestamp`, `open`, `high`, `low`, `close`, `volume`) в `DATA_DIR/BTCUSDT/klines_1m/YYYY-MM.parquet` при `USE_MOCK_DATA = True`.
4. **Train, evaluate & backtest:** импорт `KlinesDataset`, `save_tokenizers`, `build_model`, `configured_class_weights`, `seed_all`, `ResumableRandomSampler`, `Trainer`, `predict_classes`, `print_report`, `backtest_dataset`, `print_result` напрямую из пакета `marketglot`. Токенизаторы обучаются только на `train`-сплите и передаются в `val` и `test`.
5. **Save artifacts to Google Drive:** сохранение в `ARTIFACTS_ROOT/run_<YYYYMMDD_HHMMSS>/`:
   - `checkpoints/best.pt`
   - `tokenizers/{delta_params.json, volatility.npy, volume.npy}`
   - `config.json`, `train_metrics.json`, `test_metrics.json`, `backtest.json`, `predictions.npz`

## Выбор аппаратного ускорителя в Colab

Рекомендуется **T4 GPU** (`torch.cuda.is_available()` подхватывается автоматически; модель ~3.3M параметров свободно помещается в 16 ГБ VRAM). TPU v5e-1 не поддерживается из коробки.

## Проверка

- `tasks/_smoke_test_notebook.py` — извлекает code-ячейки (пропуская `%pip`), подставляет компактные размеры в конфиг и прогоняет пайплайн на мини-синтетике.
- `tasks/_smoke_test_all.py` — запускает смоук-тест для всех 7 ноутбуков репозитория.
