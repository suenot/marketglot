"""Is there a signal after costs? Cheap models on candles, purged walk-forward, no tuning.

    python -m baselines.walk_forward --out runs/baselines.json
    python -m baselines.walk_forward --flow --out runs/order_flow.json
    python -m baselines.walk_forward --book --out runs/book_and_interest.json

Direction: return of the next hour, entered at the next open. Volatility: log realized
volatility of the next hour. Every fold trains on the year before it, minus an embargo.
With ``--flow`` a second LightGBM also sees the order flow, with ``--book`` the book depth and
the open interest. All models are compared on the same signals.

Every configuration is written to the trial ledger ``baselines/trials.jsonl`` before the report is
shown, and the report names the best one of the whole ledger, corrected for the number of tries.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baselines.book_and_interest import build_book_features, build_interest_features, load_rows
from baselines.features import DAY, build_features, direction_target, traded_until_exit, volatility_target
from baselines.order_flow import build_flow_features, load_flow
from common.backtest import BacktestEngine
from common.config import data_root
from common.trials import best_trial, daily_statistics, read, record

# Months from here on are the untouched holdout: opened once, after the rules are frozen.
HOLDOUT_START = "2026-03"
MINUTE_US = 60_000_000
HAR_FEATURES = ["volatility_60", "volatility_240", f"volatility_{DAY}", f"volatility_{7 * DAY}", "hour_sin", "hour_cos"]
COSTS = {"free": (0.0, 0.0), "commission": (4e-4, 0.0), "commission+slippage": (4e-4, 5e-4)}
FULL_COSTS = "commission+slippage"
LEDGER = Path(__file__).with_name("trials.jsonl")
Models = dict[str, Callable[[], object]]


@dataclass(frozen=True)
class Fold:
    name: str
    train: np.ndarray
    test: np.ndarray


def load_candles(folder: Path, last: str) -> pd.DataFrame:
    """Candles of all months up to ``last``; holdout months and time gaps are errors."""
    if last >= HOLDOUT_START:
        raise ValueError(f"{last} is in the holdout, which starts at {HOLDOUT_START}")
    files = [path for path in sorted(Path(folder).glob("*.parquet")) if path.stem <= last]
    if not files:
        raise FileNotFoundError(f"no candles up to {last} in {folder}")
    candles = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
    if (np.diff(candles["ts_us"]) != MINUTE_US).any():
        raise ValueError("the candles have a time gap")
    return candles


def make_folds(ts_us: np.ndarray, first: str, last: str, *, horizon: int, train_days: int = 365,
               embargo: int = DAY, step: int = 5, months: int = 3) -> list[Fold]:
    """Test periods of ``months`` months from ``first`` to ``last``, as row numbers.

    A label of row t is known at row t + 1 + horizon. Training labels end more than
    ``embargo`` minutes before the test period, test labels end inside it.
    """
    rows = np.arange(0, len(ts_us), step)
    known = rows + 1 + horizon
    folds = []
    for month in pd.period_range(first, last, freq="M")[::months]:
        bounds = [pd.Timestamp(str(edge)).value // 1000 for edge in (month, month + months)]
        start, end = np.searchsorted(ts_us, bounds)
        train = rows[(rows >= start - train_days * DAY) & (known < start - embargo)]
        test = rows[(rows >= start) & (known < end)]
        folds.append(Fold(str(month), train, test))
    return folds


def direction_models() -> Models:
    return {"lgbm": gradient_boosting, "ridge": lambda: make_pipeline(StandardScaler(), Ridge(1000.0))}


def volatility_models() -> Models:
    return {"lgbm": gradient_boosting}


def gradient_boosting():
    # Imported here: on macOS its OpenMP runtime can clash with the one of torch.
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.7,
        subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, random_state=42, verbose=-1,
    )


def predict(candles: pd.DataFrame, features: pd.DataFrame, folds: list[Fold], *, horizon: int,
            direction: Models, volatility: Models, optional: Collection[str] = ()) -> pd.DataFrame:
    """Out-of-sample forecasts of every model, one row per test signal.

    A signal needs all features except the ``optional`` ones.
    """
    returns, log_volatility = direction_target(candles, horizon), volatility_target(candles, horizon)
    complete = np.isfinite(features.drop(columns=list(optional))).all(axis=1).to_numpy()
    usable = (complete & np.isfinite(returns) & np.isfinite(log_volatility)
              & traded_until_exit(candles, horizon))
    parts = []
    for fold in folds:
        train, test = fold.train[usable[fold.train]], fold.test[usable[fold.test]]
        x_train, x_test = features.iloc[train], features.iloc[test]
        limit = np.quantile(np.abs(returns[train]), 0.995)
        clipped = np.clip(returns[train], -limit, limit)
        har = make_pipeline(StandardScaler(), Ridge(1.0)).fit(x_train[HAR_FEATURES], log_volatility[train])
        part = {
            "row": test, "fold": fold.name, "return": returns[test], "volatility": log_volatility[test],
            "train_volatility": log_volatility[train].mean(),
            "direction_reversal": -x_test["return_60"].to_numpy(),
            "volatility_last_hour": x_test["volatility_60"].to_numpy(),
            "volatility_har": har.predict(x_test[HAR_FEATURES]),
        }
        for name, build in direction.items():
            part[f"direction_{name}"] = build().fit(x_train, clipped).predict(x_test)
        for name, build in volatility.items():
            part[f"volatility_{name}"] = build().fit(x_train, log_volatility[train]).predict(x_test)
        parts.append(pd.DataFrame(part))
    return pd.concat(parts, ignore_index=True)


def day_bootstrap_ci(values: np.ndarray, day: np.ndarray, *, samples: int = 2000, seed: int = 1) -> list[float]:
    """95% interval of the mean when values inside one day are not independent."""
    _, group = np.unique(day, return_inverse=True)
    totals, counts = np.bincount(group, weights=values), np.bincount(group)
    picks = np.random.default_rng(seed).integers(len(counts), size=(samples, len(counts)))
    means = totals[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def direction_report(result: pd.DataFrame, names: list[str]) -> dict:
    day = result["row"].to_numpy() // DAY
    report = {}
    for name in names:
        column = f"direction_{name}"
        forecast = result[column].to_numpy()
        gross = np.sign(forecast) * result["return"].to_numpy() * 1e4
        # The threshold is taken inside the test fold: slightly optimistic, an upper bound.
        strong = result.groupby("fold")[column].transform(lambda s: s.abs() >= s.abs().quantile(0.9)).to_numpy()
        ranks = [fold[column].corr(fold["return"], method="spearman") for _, fold in result.groupby("fold")]
        report[name] = {
            "ic": float(np.mean(ranks)), "ic_by_fold": [float(rank) for rank in ranks],
            "hit_rate": float((gross > 0).mean()),
            "gross_bps": float(gross.mean()), "gross_bps_ci": day_bootstrap_ci(gross, day),
            "top_decile_bps": float(gross[strong].mean()),
            "top_decile_bps_ci": day_bootstrap_ci(gross[strong], day[strong]),
        }
    return report


def money_report(candles: pd.DataFrame, result: pd.DataFrame, names: list[str], *, horizon: int,
                 gates_bps: tuple[int, ...] = (0, 8, 18), days: np.ndarray | None = None) -> dict:
    """One position at a time, held for the horizon; a gate skips forecasts below that many bps.

    The daily result counts every day from the first signal to the last exit, or only ``days``
    (row number // 1440) when the test covers a sample of days.
    """
    rows = result["row"].to_numpy()
    first, last = rows[0], rows[-1] + horizon + 2
    if days is None:
        days = np.arange(rows[0] // DAY, (last - 1) // DAY + 1)
    closes, opens = (candles[name].to_numpy(float)[first:last] for name in ("close", "open"))
    report = {}
    for name in names:
        forecast = result[f"direction_{name}"].to_numpy()
        for gate in gates_bps:
            signals = np.select([forecast > gate / 1e4, forecast < -gate / 1e4], [2, 0], 1).astype(np.int8)
            for cost, (commission, slippage) in COSTS.items():
                engine = BacktestEngine(commission, stop_loss=-1.0, take_profit=9.0, max_hold=horizon, slippage=slippage)
                run = engine.run(closes, signals, opens=opens, signal_indices=rows - first)
                net = np.array([trade.pnl for trade in run.trades]) * 1e4
                day = (np.array([trade.entry_idx for trade in run.trades], dtype=int) + first) // DAY
                report[f"{name}/{gate}bps/{cost}"] = {
                    "pnl": run.total_pnl, "trades": run.trade_count, "sharpe": run.sharpe,
                    "net_bps": float(net.mean()) if len(net) else None,
                    "net_bps_ci": day_bootstrap_ci(net, day) if len(net) else None,
                    "daily": daily_statistics(net / 1e4, np.searchsorted(days, day), len(days)),
                }
    return report


def volatility_report(result: pd.DataFrame, names: list[str], *, reference: str = "har") -> dict:
    truth, day = result["volatility"].to_numpy(), result["row"].to_numpy() // DAY
    baseline = np.mean((truth - result["train_volatility"]) ** 2)
    errors = {name: (truth - result[f"volatility_{name}"].to_numpy()) ** 2 for name in {*names, reference}}
    report = {}
    for name in names:
        ratio = np.exp(2 * (truth - result[f"volatility_{name}"].to_numpy()))
        gain = pd.Series(errors[reference] - errors[name])
        report[name] = {
            "r2": float(1 - errors[name].mean() / baseline),
            "qlike_median": float(np.median(ratio - np.log(ratio) - 1)),
            "mse": float(errors[name].mean()),
            f"mse_gain_over_{reference}_ci": day_bootstrap_ci(gain.to_numpy(), day),
            f"folds_better_than_{reference}": int((gain.groupby(result["fold"]).mean() > 0).sum()),
        }
    return report


def verdict(report: dict, model: str) -> dict:
    """The rule of the roadmap for new data, written down before the first runs (issues #18 and #20)."""
    money = report["money"][f"{model}/18bps/{FULL_COSTS}"]
    better = report["volatility"][model]["folds_better_than_lgbm"]
    interval = money["net_bps_ci"]
    return {
        "trades": money["trades"], "net_bps": money["net_bps"], "net_bps_ci": interval,
        "direction_passes": interval is not None and interval[0] > 0,
        "periods_with_better_volatility": better,
        "volatility_passes": better >= 7,
    }


def describe(model: object, features: int, *extra_data: str) -> dict:
    """What the ledger says about a model: its data and the settings that are not default."""
    return {"data": ["candles", *extra_data], "features": features,
            "model": model if isinstance(model, str) else " ".join(repr(model).split())}


def trials_of(report: dict, models: dict[str, dict], setting: dict) -> list[dict]:
    """Every configuration of a report for the ledger: directions at full costs, one per threshold, and volatility."""
    trials = []
    for key, money in report["money"].items():
        name, gate, costs = key.split("/")
        if costs == FULL_COSTS:
            commission, slippage = COSTS[costs]
            rule = {"gate_bps": int(gate.removesuffix("bps")), "commission": commission, "slippage": slippage}
            trials.append({"kind": "direction", "config": setting | models[name] | rule,
                           "result": {"trades": money["trades"], "net_bps": money["net_bps"], **money["daily"]}})
    for name, scores in report["volatility"].items():
        trials.append({"kind": "volatility", "config": setting | models[name],
                       "result": {score: value for score, value in scores.items() if not score.endswith("_ci")}})
    return trials


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--first", default="2024-03", help="first test month")
    parser.add_argument("--last", default="2026-02", help="last test month, before the holdout")
    parser.add_argument("--horizon", type=int, default=60, help="minutes")
    parser.add_argument("--flow", action="store_true", help="add order flow from common.download_flow")
    parser.add_argument("--book", action="store_true",
                        help="add book depth and open interest from common.download_daily")
    parser.add_argument("--out", type=Path, help="write the report as JSON")
    parser.add_argument("--ledger", type=Path, default=LEDGER, help="trial ledger to append to (default: %(default)s)")
    args = parser.parse_args()
    if args.out and args.out.resolve() == args.ledger.resolve():
        parser.error("--out would replace the ledger")
    read(args.ledger)  # a broken ledger has to stop the run now, not after the work

    data = data_root() / args.symbol
    candles = load_candles(data / "klines_1m", args.last)
    folds = make_folds(candles["ts_us"].to_numpy(), args.first, args.last, horizon=args.horizon)
    features = build_features(candles)
    result = predict(candles, features, folds, horizon=args.horizon,
                     direction=direction_models(), volatility=volatility_models())
    boosted = ["lgbm"]
    models = {
        "lgbm": describe(gradient_boosting(), features.shape[1]),
        "ridge": describe(direction_models()["ridge"](), features.shape[1]),
        "reversal": describe("reversal of the last hour", 1),
        "last_hour": describe("volatility of the last hour", 1),
        "har": describe("HAR", len(HAR_FEATURES)),
    }

    def add_model(name: str, extra: pd.DataFrame, *data: str, optional: Collection[str] = ()) -> None:
        nonlocal result
        model = {name: gradient_boosting}
        added = predict(candles, features.join(extra), folds, horizon=args.horizon,
                        direction=model, volatility=model, optional=optional)
        if not added["row"].equals(result["row"]):
            raise ValueError(f"the data of {name} lacks some of the signals")
        result = result.join(added.filter(like=name))
        boosted.append(name)
        models[name] = describe(gradient_boosting(), features.shape[1] + extra.shape[1], *data)

    if args.flow:
        add_model("lgbm_flow", build_flow_features(load_flow(data / "flow_1m", candles), candles), "order flow")
    if args.book:
        book = build_book_features(load_rows(data / "book_depth", candles), candles)
        interest = build_interest_features(load_rows(data / "metrics", candles), candles)
        add_model("lgbm_book", book.join(interest), "book depth", "open interest", optional=[*book, *interest])
    report = {
        "signals": len(result), "folds": [fold.name for fold in folds],
        "mean_abs_return_bps": float(result["return"].abs().mean() * 1e4),
        "direction": direction_report(result, [*boosted, "ridge", "reversal"]),
        "money": money_report(candles, result, [*boosted, "ridge"], horizon=args.horizon)
        | money_report(candles, result, ["reversal"], horizon=args.horizon, gates_bps=(0,)),
        "volatility": volatility_report(result, ["last_hour", "har", *boosted]),
    }
    for name in boosted[1:]:
        report["volatility"][name] |= volatility_report(result, [name], reference="lgbm")[name]
    if args.flow:
        report["order_flow"] = verdict(report, "lgbm_flow")
    if args.book:
        rows = result["row"].to_numpy()
        report["book_and_interest"] = verdict(report, "lgbm_book") | {
            "signals_without_book": float(book["book_balance_1_1"].isna().to_numpy()[rows].mean()),
            "signals_without_interest": float(interest["interest_change_5"].isna().to_numpy()[rows].mean()),
        }
    setting = {"symbol": args.symbol, "first": args.first, "last": args.last, "horizon": args.horizon}
    record(args.ledger, trials_of(report, models, setting))
    report["best_trial"] = best_trial(args.ledger)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
