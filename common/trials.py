"""Ledger of every tested configuration, and how much of its best result is luck.

The ledger is a file in git with one JSON line per trial: ``kind``, ``config``, ``result`` and the
time ``ts_us``. The best of many tries looks good by luck alone, so the best trial is judged by the
deflated Sharpe ratio of Bailey and López de Prado (2014). It corrects for the number of tries, not
for look-ahead: a leak passes it easily.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np

NORMAL = NormalDist()
DAYS_A_YEAR = 365


def daily_statistics(returns: np.ndarray, day: np.ndarray, days: int) -> dict:
    """Sharpe ratio, skew and kurtosis of the return per day; days without a trade count as zero."""
    daily = np.bincount(day, weights=returns, minlength=days)
    deviation = daily.std()
    if deviation == 0:
        return {"days": days, "sharpe": None, "skew": None, "kurtosis": None}
    centered = (daily - daily.mean()) / deviation
    return {"days": days, "sharpe": float(daily.mean() / deviation),
            "skew": float((centered**3).mean()), "kurtosis": float((centered**4).mean())}


def expected_best(trials: int) -> float:
    """Expected maximum of that many independent standard normal values."""
    if trials == 1:
        return 0.0
    return ((1 - np.euler_gamma) * NORMAL.inv_cdf(1 - 1 / trials)
            + np.euler_gamma * NORMAL.inv_cdf(1 - 1 / (trials * math.e)))


def probability_above(benchmark: float, *, sharpe: float, skew: float, kurtosis: float, days: int) -> float:
    """Probability that the true Sharpe ratio per day is above ``benchmark``, for returns that are not normal."""
    spread = math.sqrt(1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2)
    return NORMAL.cdf((sharpe - benchmark) * math.sqrt(days - 1) / spread)


def same_value(one: object, other: object) -> bool:
    """Counts have to be equal, other numbers may differ by the rounding of another machine."""
    if isinstance(one, float) and isinstance(other, float):
        return math.isclose(one, other, rel_tol=1e-4, abs_tol=1e-12)
    return one == other


def is_known(trial: dict, known: list[dict]) -> bool:
    result = trial["result"]
    return any(row["kind"] == trial["kind"] and row["config"] == trial["config"]
               and row["result"].keys() == result.keys()
               and all(same_value(row["result"][name], result[name]) for name in result) for row in known)


def read(ledger: Path) -> list[dict]:
    """Every trial once: two branches or two runs at the same time can leave the same line twice."""
    trials = []
    for line in ledger.read_text().splitlines() if ledger.exists() else []:
        trial = json.loads(line)
        if not is_known(trial, trials):
            trials.append(trial)
    return trials


def record(ledger: Path, trials: list[dict]) -> None:
    """Append the trials that are not in the ledger yet. A changed result of a known configuration is a new trial."""
    known, lines = read(ledger), []
    for trial in trials:
        if not is_known(trial, known):
            known.append(trial)
            lines.append(json.dumps({"ts_us": time.time_ns() // 1000} | trial) + "\n")
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as file:
        file.write("".join(lines))


def best_trial(ledger: Path) -> dict:
    """The best direction trial of the whole ledger, deflated for all of them, traded or not.

    Luck is the expected best of as many configurations without skill. The variance of their Sharpe
    ratios is 1 / (days - 1), so the best one is chosen by its Sharpe ratio times the root of that
    length: a short test has a high ratio by luck more often. The variance between the trials would
    mostly measure how much they pay in costs.
    """
    trials = [row for row in read(ledger) if row["kind"] == "direction"]
    traded = [row for row in trials if row["result"]["sharpe"] is not None]
    if not traded:
        return {"trials": len(trials)}
    best = max(traded, key=lambda row: row["result"]["sharpe"] * math.sqrt(row["result"]["days"] - 1))
    result = {name: best["result"][name] for name in ("sharpe", "skew", "kurtosis", "days")}
    luck = expected_best(len(trials)) / math.sqrt(result["days"] - 1)
    year = math.sqrt(DAYS_A_YEAR)
    return {"trials": len(trials), "config": best["config"], "sharpe_per_year": result["sharpe"] * year,
            "luck_per_year": luck * year, "deflated_sharpe": probability_above(luck, **result)}
