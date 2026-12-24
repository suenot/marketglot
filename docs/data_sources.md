# Источники рыночных данных

Откуда брать данные для обучения моделей marketglot.

## Минутные свечи (klines)

- **Источник:** открытый архив Binance (data.binance.vision), фьючерсы USDT-M. Каждый месяц сверяется с опубликованной контрольной суммой.
- **Скачать:** `python -m common.download_klines --symbol BTCUSDT --start 2023-02 --end 2026-02`.
- **Папка:** `MARKETGLOT_DATA`, по умолчанию `data/` в корне репозитория. Ее читают все проекты; `data.data_dir` в конфиге ее переопределяет.
- **Формат:** parquet по месяцам, `{SYMBOL}/klines_1m/YYYY-MM.parquet`. Время: `ts_us` (микросекунды) и `timestamp` (секунды, его читают датасеты).
- **Полный внутренний набор:** 262 символа, 43 GB, те же папки и формат; еще есть `klines_1s` и `klines_100ms`. В открытом доступе его нет.

## Поток сделок по минутам (aggTrades)

- **Источник:** тот же архив, все агрегированные сделки со стороной агрессора. `is_buyer_maker = true` значит, что агрессором был продавец.
- **Скачать:** `python -m common.download_flow --start 2023-02 --end 2026-02`. Три года BTCUSDT это около 20 GB архивов. После проверки контрольной суммы и сжатия в минуты архив удаляется, `--keep-raw` его оставляет.
- **Папка:** `{SYMBOL}/flow_1m/YYYY-MM.parquet`, около 9 MB на месяц. Строки совпадают со свечами минута в минуту, время `ts_us` в микросекундах.
- **Проверка:** скрипт сравнивает объем и покупки за день со свечами. В отдельных минутах они расходятся на несколько процентов: сделка у границы минуты может попасть в соседнюю свечу. За день расхождения почти нет.

| Колонки | Что внутри |
|---------|------------|
| `buy_volume`, `sell_volume`, `buy_trades`, `sell_trades` | Объем в BTC и число сделок, где агрессор покупал или продавал |
| `usd_buy_0..4`, `usd_sell_0..4` | Доллары по размеру сделки: до 1 тыс., до 10 тыс., до 100 тыс., до 1 млн, больше |
| `usd_*_late` | Последние 10 секунд минуты |
| `usd_*_high`, `usd_*_low` | Верхняя и нижняя четверть диапазона минуты |
| `poc`, `imbalance_levels` | Цена с наибольшим объемом; уровни по 0.01%, где одна сторона торговала втрое больше другой (покупки минус продажи) |
| `rv_1s`, `rv_10s` | Сумма квадратов доходностей за 1 и 10 секунд |
| `flow_squared`, `flow_return` | Посекундный чистый поток в квадрате и его произведение с доходностью: из них считается влияние потока на цену |

## Другие данные из архива Binance (пока не используются)

Фьючерсы USDT-M, файлы по дням: `data.binance.vision/data/futures/um/daily/<набор>/BTCUSDT/`. Проверено 2026-12-24.

| Набор | С какой даты | Что внутри |
|-------|--------------|------------|
| `bookDepth` | 2023-01-01 | Объем стакана в пределах 1-5% от цены, около двух раз в минуту |
| `metrics` | 2020-09-01 | Открытый интерес, соотношения long/short и покупок к продажам, раз в 5 минут |
| `bookTicker` | 2023-05-16 по 2024-03-30 | Лучшие bid и ask, дальше архив не ведется |
| `fundingRate` (папка `monthly`) | 2020-01 | Ставка финансирования |

Что из этого и когда идет в работу: [план развития](../projects.md#roadmap).

## L2 ордербук — прод warehouse (локально данных НЕТ)

Сервис `w_warehouse/warehouse/` (Go API + collector), прод: `https://warehouse.marketmaker.cc`.
Коллектор пишет L2-стаканы по WebSocket с 6 бирж (bybit, okx, mexc, bitget, kucoin, gate)
с **2026-06-01**, история прирастает ежедневно.

### API (без авторизации)

```text
GET https://warehouse.marketmaker.cc/api/v1/data/{SYMBOL}/orderbook
    → {"exchanges": {"bybit": {"days": 10, "first": "2026-06-01", "last": "2026-06-10"}, ...}}
GET .../orderbook/{exchange}          → список дней
GET .../orderbook/{exchange}/{date}   → [{"file", "size_bytes", "url"}, ...]
```

### Скачивание файлов (анонимный S3)

```text
https://s3.warehouse.marketmaker.cc/warehouse-data/{SYMBOL}/orderbook/{exchange}/{YYYY-MM-DD}/{HH}_delta.parquet.zst
https://s3.warehouse.marketmaker.cc/warehouse-data/{SYMBOL}/orderbook/{exchange}/{YYYY-MM-DD}/{HH}_snapshot.parquet.zst
```

Бывают ротации `.1`, `.2`, … у дельт и у снапшотов (реконнект коллектора), например `{HH}_delta.parquet.zst.1`.
`.parquet.zst` — это обычный parquet с zstd-компрессией колонок, читается
`pd.read_parquet()` напрямую.

### Модель хранения и схемы

- **Снапшот** (раз в час, не обязательно в его начале, ~400 строк = 200 уровней на сторону):
  `ts:int64(ms), last_update_id, side(bid|ask), price, qty`.
- **Дельты** (~500k строк/час, ~3–4 MB zst):
  `event_time:int64(ms), recv_time, first_update_id, final_update_id, side, price, qty`;
  `qty=0` означает, что уровень удален.
- **Книга на момент T** = последний снапшот ≤ T + проигрыш следующих за ним дельт по
  (`event_time`, `final_update_id`) до T. Первая из них имеет `first_update_id` на единицу
  больше `last_update_id` снапшота. Пропуск номера делает книгу неизвестной до нового снапшота.
- Объем: ~85 MB/день на пару символ-биржа.

### Быстрый путь: rsync с сервера по локальной сети

Если вы в одной сети с сервером данных, их можно
тянуть напрямую с диска сервера — на порядок быстрее, чем через публичный S3
(~25 MB/с по LAN против ~1.5 MB/с через CDN):

```sh
rsync -a --exclude="*.part" \
  <user>@<server>:<data-root>/XRPUSDT/orderbook/bybit/2026-06-05 \
  orderbook_encoder/data/raw/XRPUSDT/bybit/
```

Адрес сервера и корень данных в документации не публикуются (layout тот же,
что и в S3: `{SYMBOL}/orderbook/{exchange}/{YYYY-MM-DD}/`). `*.part` — недокачанные
файлы коллектора, исключать.
### Покрытие (на 2026-06-10)

| Символ | Биржи | С |
|--------|-------|---|
| XRPUSDT, DRIFTUSDT | 5–6 бирж | 2026-06-01 |
| BTCUSDT | bybit, mexc | 2026-06-02 |

Готовый загрузчик: `orderbook_encoder/scripts/download_data.py`.

## L2 ордербук — вендор CryptoHFTData (глубокая история)

**<https://www.cryptohftdata.com/>** — платный вендор почасовых L2-ордербуков
(binance_futures и др.), история глубже, чем у нашего коллектора. Нужен API-токен
(`CRYPTOHFTDATA_API_TOKEN`).

В warehouse уже есть демон-бэкфиллер `w_warehouse/warehouse/warehouse-collector/collector/hftdata.py`:
качает вендорные часы в то же дерево `{SYMBOL}/{data_type}/{exchange}/{YYYY-MM-DD}/{HH}.parquet.zst`,
цель бэкфилла — до 2025-08-01 (`HFT_BACKFILL_START`). На 2026-06-10 вендорные данные
в API warehouse еще не видны — при необходимости глубокой истории качать у вендора напрямую.

## Funding rates

В S3-каталоге warehouse лежат `{SYMBOL}_funding.csv` (см. `catalog.json` в корне бакета).

## Каталог всей публичной раздачи

```text
https://warehouse.marketmaker.cc/api/v1/distribution        → дескриптор (S3, IPFS, объемы)
https://s3.warehouse.marketmaker.cc/warehouse-data/catalog.json → все символы + manifest.json на символ
```

В публичную S3-раздачу klines/trades попадают через publisher, а ордербук — только
через `/orderbook` API-эндпоинты (из bulk-каталога он исключен).
