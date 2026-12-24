import json

import numpy as np
import pytest

from common.trials import best_trial, daily_statistics, expected_best, probability_above, record


def direction(sharpe, *, days=730, skew=0.0, kurtosis=3.0, **config):
    return {"kind": "direction", "config": config,
            "result": {"trades": 100, "days": days, "sharpe": sharpe, "skew": skew, "kurtosis": kurtosis}}


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_the_correction_gives_the_numbers_of_the_paper():
    # Bailey and López de Prado (2014), "A numerical example": 100 trials over five years of 250 days
    luck = expected_best(100) * np.sqrt(0.5 / 250)

    assert luck == pytest.approx(0.1132, abs=1e-4)
    assert probability_above(luck, sharpe=2.5 / np.sqrt(250), skew=-3, kurtosis=10, days=1250) == pytest.approx(
        0.9004, abs=1e-4)


def test_one_trial_needs_no_correction():
    assert expected_best(1) == 0


def test_expected_best_matches_the_best_of_random_draws():
    draws = np.random.default_rng(0).standard_normal((20_000, 30)).max(axis=1)

    assert expected_best(30) == pytest.approx(draws.mean(), abs=0.03)


def test_days_without_a_trade_count():
    statistics = daily_statistics(np.array([0.01, 0.02, -0.01]), np.array([0, 0, 3]), days=5)
    daily = np.array([0.03, 0, 0, -0.01, 0])
    centered = (daily - daily.mean()) / daily.std()

    assert statistics == pytest.approx({
        "days": 5, "sharpe": daily.mean() / daily.std(),
        "skew": (centered**3).mean(), "kurtosis": (centered**4).mean(),
    })


def test_a_configuration_that_never_traded_has_no_sharpe_ratio():
    assert daily_statistics(np.array([]), np.array([], dtype=int), days=5) == {
        "days": 5, "sharpe": None, "skew": None, "kurtosis": None}


def test_a_new_trial_is_a_new_line_with_its_time(tmp_path):
    ledger = tmp_path / "new" / "trials.jsonl"

    record(ledger, [direction(0.01, gate_bps=0), direction(0.02, gate_bps=8)])
    record(ledger, [direction(0.03, gate_bps=18)])

    assert [row["config"]["gate_bps"] for row in lines(ledger)] == [0, 8, 18]
    assert all(row["ts_us"] > 1_700_000_000_000_000 for row in lines(ledger))


def test_a_repeated_trial_is_not_counted_twice(tmp_path):
    ledger = tmp_path / "trials.jsonl"
    record(ledger, [direction(0.01, gate_bps=8), direction(None, gate_bps=18)])
    before = ledger.read_text()

    # another machine may differ in the last digits
    record(ledger, [direction(0.01 * (1 + 1e-9), gate_bps=8), direction(None, gate_bps=18)])

    assert ledger.read_text() == before


def test_a_changed_result_of_the_same_configuration_is_another_trial(tmp_path):
    ledger = tmp_path / "trials.jsonl"
    record(ledger, [direction(0.01, gate_bps=8)])
    record(ledger, [direction(0.02, gate_bps=8)])
    record(ledger, [direction(None, gate_bps=8)])

    assert [row["result"]["sharpe"] for row in lines(ledger)] == [0.01, 0.02, None]


def test_one_more_trade_is_another_result(tmp_path):
    ledger = tmp_path / "trials.jsonl"
    trial = direction(0.01, gate_bps=8)
    record(ledger, [trial | {"result": trial["result"] | {"trades": 16165}}])
    record(ledger, [trial | {"result": trial["result"] | {"trades": 16166}}])

    assert [row["result"]["trades"] for row in lines(ledger)] == [16165, 16166]


def test_a_zero_and_a_rounding_error_are_the_same_result(tmp_path):
    ledger = tmp_path / "trials.jsonl"
    record(ledger, [direction(0.0, gate_bps=8)])
    record(ledger, [direction(1e-17, gate_bps=8)])

    assert len(lines(ledger)) == 1


def test_the_same_trial_twice_counts_once(tmp_path):
    ledger = tmp_path / "trials.jsonl"
    record(ledger, [direction(0.01, gate_bps=8), direction(0.01, gate_bps=8)])
    assert len(lines(ledger)) == 1

    # two branches or two runs at once can each add the same line
    ledger.write_text(ledger.read_text() * 2)
    assert best_trial(ledger)["trials"] == 1


def test_the_same_numbers_of_another_kind_are_another_trial(tmp_path):
    ledger = tmp_path / "trials.jsonl"
    trial = direction(0.01, gate_bps=8)
    record(ledger, [trial, trial | {"kind": "volatility"}])

    assert [row["kind"] for row in lines(ledger)] == ["direction", "volatility"]


def noise(trials, seed, drag=0.0):
    """Daily returns of configurations without skill, some of them paying costs."""
    returns = np.random.default_rng(seed).standard_normal((trials, 730)) * 0.01
    return returns - np.linspace(0, drag, trials)[:, None] * 0.01


def record_returns(ledger, returns):
    day = np.arange(returns.shape[1])
    record(ledger, [{"kind": "direction", "config": {"number": i}, "result": daily_statistics(row, day, len(day))}
                    for i, row in enumerate(returns)])


def test_the_best_of_many_useless_configurations_does_not_pass(tmp_path):
    ledger = tmp_path / "trials.jsonl"
    record_returns(ledger, noise(200, seed=1))

    best = best_trial(ledger)
    result = lines(ledger)[best["config"]["number"]]["result"]

    # alone it would look like a discovery
    assert probability_above(0, **result) > 0.95
    assert best["trials"] == 200
    assert best["deflated_sharpe"] < 0.95
    assert best["sharpe_per_year"] == pytest.approx(result["sharpe"] * np.sqrt(365))


def test_a_real_edge_passes_next_to_configurations_that_lose_to_costs(tmp_path):
    ledger = tmp_path / "trials.jsonl"
    returns = noise(30, seed=2, drag=1.5)  # the last ones lose 1.5 standard deviations a day
    returns[7] = noise(1, seed=3)[0] + 0.0026  # true Sharpe ratio of 5 a year
    record_returns(ledger, returns)

    best = best_trial(ledger)

    assert best["config"] == {"number": 7}
    assert best["deflated_sharpe"] > 0.95
    assert 0 < best["luck_per_year"] < best["sharpe_per_year"]


def test_configurations_without_trades_and_only_directions_are_counted(tmp_path):
    ledger = tmp_path / "trials.jsonl"
    record(ledger, [direction(0.05, gate_bps=8), direction(None, gate_bps=18),
                    {"kind": "volatility", "config": {}, "result": {"mse": 0.1}}])

    best = best_trial(ledger)

    assert best["trials"] == 2
    assert best["config"] == {"gate_bps": 8}


def test_the_best_configuration_has_the_highest_sharpe_ratio_not_the_highest_probability(tmp_path):
    ledger = tmp_path / "trials.jsonl"
    # rare large losses make the higher Sharpe ratio less certain
    record(ledger, [direction(0.20, name="even"), direction(0.21, name="uneven", skew=-6, kurtosis=60)])

    best = best_trial(ledger)

    assert best["config"] == {"name": "uneven"}
    assert best["deflated_sharpe"] == pytest.approx(
        probability_above(expected_best(2) / np.sqrt(729), sharpe=0.21, skew=-6, kurtosis=60, days=730))


def test_a_high_sharpe_ratio_of_a_short_test_does_not_hide_a_longer_one(tmp_path):
    ledger = tmp_path / "trials.jsonl"
    record(ledger, [direction(0.30, days=60, name="two months"), direction(0.20, days=730, name="two years")])

    best = best_trial(ledger)

    assert best["config"] == {"name": "two years"}
    assert best["luck_per_year"] == pytest.approx(expected_best(2) / np.sqrt(729) * np.sqrt(365))


def test_without_a_single_trade_there_is_no_best_configuration(tmp_path):
    ledger = tmp_path / "trials.jsonl"
    record(ledger, [direction(None, gate_bps=18)])

    assert best_trial(ledger) == {"trials": 1}
