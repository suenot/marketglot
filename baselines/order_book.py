"""Does the order book hold a signal for the next hour that is larger than the costs? (issue #24)

    python -m common.download_orderbook --start 2023-03-01 --end 2026-02-28 --every 12
    python -m baselines.order_book --out runs/order_book.json

LightGBM and ridge, each on candles alone and on candles with the book, on the same signals of
the sampled days. Every test period trains on all sampled days before it, minus an embargo.
The book is the one of Bybit, candles and fills are those of Binance. Row ``t`` of the features
uses the book up to the close of minute ``t``, and only minutes of the same unbroken stretch.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from baselines.features import DAY, EPS, build_features
from baselines.walk_forward import (
    FULL_COSTS, HAR_FEATURES, LEDGER, describe, direction_models, direction_report, load_candles, make_folds,
    money_report, predict, trials_of, volatility_models, volatility_report,
)
from common.config import data_root
from common.download_orderbook import sampled_days
from common.trials import best_trial, read, record

MINUTE_US = 60_000_000
SECONDS = ["ts_us", *(f"{side}_{value}" for side in ("bid", "ask")
                      for value in ("price_1", "quantity_1", "depth_2", "added", "removed")), "order_flow"]
MEANS = ["top_balance", "near_balance", "depth", "weighted_price", "spread"]
SUMS = ["order_flow", "net_added", "changed"]
COSTS_BPS = 18
ENOUGH_TRADES = 100


def minutes_of(seconds: pd.DataFrame) -> pd.DataFrame:
    """One row per minute: averages of the state, sums of the flow, and the last price.

    A minute is empty when its last second or more than half of its seconds have no book.
    """
    bid, ask, bids, asks, bid_depth, ask_depth = (
        seconds[f"{side}_{value}"].astype(float) for value in ("price_1", "quantity_1", "depth_2") for side in ("bid", "ask"))
    middle, depth = (bid + ask) / 2, bid_depth + ask_depth
    table = pd.DataFrame({
        "top_balance": (bids - asks) / (bids + asks),
        "near_balance": (bid_depth - ask_depth) / (depth + EPS),
        "depth": depth,
        # the side with more orders pushes the price away from itself
        "weighted_price": ((bid * asks + ask * bids) / (bids + asks) / middle - 1) * 1e4,
        "spread": (ask - bid) / middle * 1e4,
        "order_flow": seconds["order_flow"].astype(float),
        "net_added": seconds["bid_added"] - seconds["bid_removed"] - seconds["ask_added"] + seconds["ask_removed"],
        "changed": seconds["bid_added"] + seconds["bid_removed"] + seconds["ask_added"] + seconds["ask_removed"],
        "middle": middle,
    }).astype(float)
    known = table.notna().all(axis=1)
    table = table.where(known)
    minute = seconds["ts_us"] // MINUTE_US * MINUTE_US
    groups = table.groupby(minute)
    minutes = groups[MEANS].mean().join(groups[SUMS].sum())
    minutes["middle"] = table["middle"].groupby(minute).agg(lambda prices: prices.iloc[-1])
    minutes = minutes.where(minutes["middle"].notna() & (known.groupby(minute).sum() >= 30))
    return minutes.rename_axis("ts_us").reset_index()


def load_minutes(folder: Path, days: Iterable[str]) -> pd.DataFrame:
    """Minutes of exactly these days; a day without a file is an error."""
    paths = [Path(folder) / f"{day}.parquet" for day in days]
    missing = [path.stem for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"no order book in {folder} for {', '.join(missing)}")
    return pd.concat([minutes_of(pd.read_parquet(path, columns=SECONDS)) for path in paths], ignore_index=True)


def on_candles(minutes: pd.DataFrame, candles: pd.DataFrame) -> pd.DataFrame:
    return minutes.set_index("ts_us").reindex(candles["ts_us"]).reset_index(drop=True)


def build_order_book_features(minutes: pd.DataFrame, candles: pd.DataFrame) -> pd.DataFrame:
    now = on_candles(minutes, candles)
    log_close = np.log(candles["close"].astype(float))
    minute_volatility = np.sqrt((log_close.diff().fillna(0.0) ** 2).rolling(DAY).mean()) + EPS
    traded = candles["volume"].astype(float).rolling(DAY, min_periods=1).sum().clip(lower=0) + EPS
    price_move = np.log(now["middle"]).diff()

    def mean(name: str, window: int) -> pd.Series:
        return now[name].rolling(window).mean()

    def total(values: pd.Series, window: int) -> pd.Series:
        return values.rolling(window).sum()

    features = {}
    for window in (1, 15, 60):
        features[f"top_balance_{window}"] = mean("top_balance", window)
    for window in (1, 5, 15, 60):
        features[f"near_balance_{window}"] = mean("near_balance", window)
        features[f"order_flow_{window}"] = total(now["order_flow"], window) / (
            (mean("depth", window) + EPS) * np.sqrt(window))
        features[f"net_added_{window}"] = total(now["net_added"], window) / (total(now["changed"], window) + EPS)
    for window in (1, 15):
        features[f"weighted_price_{window}"] = mean("weighted_price", window)
    for window in (15, 60):
        features[f"spread_{window}"] = mean("spread", window)
        features[f"depth_to_volume_{window}"] = np.log((mean("depth", window) + EPS) / traded)
        features[f"turnover_{window}"] = np.log((mean("changed", window) + EPS) / (mean("depth", window) + EPS))
    together = total(price_move * now["order_flow"], 60)
    flow_squared, move_squared = (total(values**2, 60).clip(lower=0) for values in (now["order_flow"], price_move))
    features["flow_return_correlation_60"] = together / (np.sqrt(flow_squared * move_squared) + EPS)
    impact = together / (flow_squared + EPS)
    for window in (15, 60):
        unexplained = total(price_move, window) - impact * total(now["order_flow"], window)
        features[f"unexplained_return_{window}"] = unexplained / (minute_volatility * np.sqrt(window))
    return pd.DataFrame(features).astype(np.float32)


def outcome(report: dict, model: str) -> str:
    """The rule of issue #24 for one model, written down before the first run."""
    money = report["money"][f"{model}/{COSTS_BPS}bps/{FULL_COSTS}"]
    interval, strongest = money["net_bps_ci"], report["direction"][model]["top_decile_bps_ci"]
    if interval and interval[0] > 0:
        return "pass"
    rejected = interval[1] < 0 if money["trades"] >= ENOUGH_TRADES else strongest[1] < COSTS_BPS
    return "reject" if rejected else "undecided"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--start", default="2023-03-01", help="first sampled day (default: %(default)s)")
    parser.add_argument("--every", type=int, default=12, help="every n-th day is sampled (default: %(default)s)")
    parser.add_argument("--first", default="2024-03", help="first test month")
    parser.add_argument("--last", default="2026-02", help="last test month, before the holdout")
    parser.add_argument("--horizon", type=int, default=60, help="minutes")
    parser.add_argument("--out", type=Path, help="write the report as JSON")
    parser.add_argument("--ledger", type=Path, default=LEDGER, help="trial ledger to append to (default: %(default)s)")
    args = parser.parse_args()
    if args.out and args.out.resolve() == args.ledger.resolve():
        parser.error("--out would replace the ledger")
    read(args.ledger)  # a broken ledger has to stop the run now, not after the work

    data = data_root() / args.symbol
    candles = load_candles(data / "klines_1m", args.last)
    last_day = pd.Timestamp(candles["ts_us"].iloc[-1], unit="us").date()
    minutes = load_minutes(data / "book_1s", sampled_days(args.start, str(last_day), args.every))
    book = build_order_book_features(minutes, candles)
    # the models on candles alone get the same signals: only minutes with a book
    plain = build_features(candles).where(np.isfinite(book).all(axis=1))
    folds = make_folds(candles["ts_us"].to_numpy(), args.first, args.last, horizon=args.horizon,
                       train_days=len(candles) // DAY + 1)

    result = predict(candles, plain, folds, horizon=args.horizon,
                     direction=direction_models(), volatility=volatility_models())
    with_book = predict(candles, plain.join(book), folds, horizon=args.horizon,
                        direction={f"{name}_orderbook": build for name, build in direction_models().items()},
                        volatility={f"{name}_orderbook": build for name, build in volatility_models().items()})
    result = result.join(with_book.filter(like="_orderbook"))

    names = [*direction_models(), *(f"{name}_orderbook" for name in direction_models())]
    rows = result["row"].to_numpy()
    tested = np.unique(rows // DAY)
    trained = np.flatnonzero(np.isfinite(plain.join(book)).all(axis=1).to_numpy())
    gap = np.abs(on_candles(minutes, candles)["middle"] / candles["close"] - 1).to_numpy()[rows] * 1e4
    report = {
        "signals": len(result), "folds": [fold.name for fold in folds],
        "days": {"training": [len(np.unique(np.intersect1d(fold.train, trained) // DAY)) for fold in folds],
                 "tested": len(tested)},
        "price_gap_bps": {"median": float(np.median(gap)), "p99": float(np.percentile(gap, 99))},
        "mean_abs_return_bps": float(result["return"].abs().mean() * 1e4),
        "direction": direction_report(result, names),
        "money": money_report(candles, result, names, horizon=args.horizon, days=tested),
        "volatility": volatility_report(result, ["last_hour", "har", "lgbm", "lgbm_orderbook"]),
    }
    report["volatility"]["lgbm_orderbook"] |= volatility_report(
        result, ["lgbm_orderbook"], reference="lgbm")["lgbm_orderbook"]

    models = {"last_hour": describe("volatility of the last hour", 1), "har": describe("HAR", len(HAR_FEATURES))}
    for name, build in direction_models().items():
        models[name] = describe(build(), plain.shape[1])
        models[f"{name}_orderbook"] = describe(build(), plain.shape[1] + book.shape[1], "order book of Bybit")
    setting = {"symbol": args.symbol, "first": args.first, "last": args.last, "horizon": args.horizon,
               "days": f"every {args.every} from {args.start}", "training": "all sampled days before the period"}
    record(args.ledger, trials_of(report, models, setting))
    report["best_trial"] = best_trial(args.ledger)
    better = report["volatility"]["lgbm_orderbook"]["folds_better_than_lgbm"]
    report["order_book"] = {name: outcome(report, name) for name in names if name.endswith("_orderbook")} | {
        "periods_with_better_volatility": better, "volatility_passes": better >= 7}
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
