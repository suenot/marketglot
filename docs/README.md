# Документация marketglot

Монорепозиторий с проектами обучения нейросетей на рыночных данных (OHLCV, индикаторы).

## Оглавление

| Раздел | Содержание |
|--------|------------|
| [Карта репозитория](repository.md) | Структура каталогов, связи между проектами |
| [Источники данных](data_sources.md) | Klines локально, L2 ордербук через warehouse API / CryptoHFTData |
| [Colab- и Kaggle-ноутбуки](colab.md) | Пути к `.ipynb`, среда, Google Drive, артефакты, смоук-проверка |
| [Порядок запуска экспериментов](training_workflow.md) | Рекомендуемая последовательность и что сравнивать |
| [Обзор проектов](../projects.md) | Краткое описание всех 9 направлений (в корне) |
| [План развития](../projects.md#roadmap) | Что продолжаем, что заморожено и при каком условии вернется |
| [Аудит, декабрь 2026](research/audit-2026-12.md) | Что показали модели, какие ошибки найдены и исправлены, правила на будущее |
| [Статьи и готовые инструменты](research/related-work.md) | 33 работы с arXiv и open source проекты с лицензиями: что взять, что нет |
| [Дешевые модели](../baselines/README.md) | LightGBM и линейные модели, walk-forward: планка для всех сетей |
| [Ресерч: diffusion-модели](research/diffusion-llms.md) | Diffusion LM (Gemini Diffusion, LLaDA) и diffusion для рынков — направление проектов 7–8 |
| [Ресерч: Kronos](research/kronos.md) | Разбор Kronos (свечи-как-язык, BSQ-токенайзер, иерархический декодер) и что перенять; запущен локально |
| [Первое обучение BTCUSDT 1m](research/btcusdt-1m-2026-09-25.md) | Итог аренды GPU, бэктесты, ограничения и следующий порядок экспериментов |
| [Открытые модели как учитель](research/open-teacher-btc1m-2026-09-26.md) | Локальное сравнение Laya, Kev-0.8B и Kev-4B с нашей сетью на BTCUSDT 1m |
| [Архив планов](superpowers/README.md) | Спека и планы апреля 2026, код с тех пор изменился |

## Быстрые ссылки

- **Colab- и Kaggle-ноутбуки** (ставят `marketglot` из GitHub через `%pip install` и импортируют пакет напрямую):
  - `token_first_transformer/token_first_transformer.ipynb`
  - `indicator_tokenizer/indicator_tokenizer.ipynb`
  - `late_fusion_agent/late_fusion_agent.ipynb`
  - `multimodal_encoder/multimodal_encoder.ipynb`
  - `moe_trading_agent/moe_trading_agent.ipynb`
  - `kaggle_notebooks/late_fusion_agent/late_fusion_agent.ipynb`
  - `kaggle_notebooks/orderbook_encoder/orderbook_encoder.ipynb`

- **Смоук-тесты**:

  ```text
  python3 tasks/_smoke_test_notebook.py
  python3 tasks/_smoke_test_all.py
  ```