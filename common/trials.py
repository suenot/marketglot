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


def read(ledger: Path) -> list[dict]:
    return [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []


def same_result(one: dict, other: dict) -> bool:
    """Equal up to the rounding differences between machines."""
    return one.keys() == other.keys() and all(
        one[name] == other[name] if None in (one[name], other[name])
        else math.isclose(one[name], other[name], rel_tol=1e-4) for name in one)


def record(ledger: Path, trials: list[dict]) -> None:
    """Append the trials that are not in the ledger yet. A changed result of a known configuration is a new trial."""
    known = read(ledger)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as file:
        for trial in trials:
            if not any(row["kind"] == trial["kind"] and row["config"] == trial["config"]
                       and same_result(row["result"], trial["result"]) for row in known):
                file.write(json.dumps({"ts_us": time.time_ns() // 1000} | trial) + "\n")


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
