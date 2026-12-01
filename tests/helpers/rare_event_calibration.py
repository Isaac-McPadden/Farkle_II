"""Independent Phase 6C-C2 calibration. Run with python -m tests.helpers.rare_event_calibration."""

from __future__ import annotations

import itertools
import json
import math
from time import perf_counter

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom

from farkle.analysis.performance import _marginal_win_intervals

SEED = 6_202_602
REPEATS = 6_000
PERMUTATIONS = np.asarray(list(itertools.permutations(range(4))))


def interval_reference(wins: int, n: int) -> tuple[float, float]:
    """Invert binomial tails directly, separately from the beta quantile implementation."""
    low = (
        0.0
        if wins == 0
        else brentq(lambda p: binom.sf(wins - 1, n, p) - 0.025, 0.0, 1.0, xtol=1e-15)
    )
    high = (
        1.0 if wins == n else brentq(lambda p: binom.cdf(wins, n, p) - 0.025, 0.0, 1.0, xtol=1e-15)
    )
    return low, high


def interval_grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    counts = np.arange(n + 1)
    intervals = _marginal_win_intervals(counts, np.full_like(counts, n), qualified=True)
    return intervals["attempted_win_ci_low"], intervals["attempted_win_ci_high"]


def coverage(n: int, p: float, bounds: tuple[np.ndarray, np.ndarray]) -> float:
    low, high = bounds
    counts = np.flatnonzero((low <= p) & (p <= high))
    return math.fsum(binom.pmf(counts, n, p))


def _enumerate_shuffle(completion: float, strengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Get the exact joint win-vector distribution by summing 24 x 9 events."""
    win_vectors = []
    probabilities = []
    for permutation in PERMUTATIONS:
        first, second = permutation[:2], permutation[2:]
        outcomes = []
        for left, right in (first, second):
            total = strengths[left] + strengths[right]
            outcomes.append(
                [
                    (None, 1 - completion),
                    (left, completion * strengths[left] / total),
                    (right, completion * strengths[right] / total),
                ]
            )
        for (winner_a, prob_a), (winner_b, prob_b) in itertools.product(*outcomes):
            wins = np.zeros(4)
            for winner in (winner_a, winner_b):
                if winner is not None:
                    wins[winner] = 1
            win_vectors.append(wins)
            probabilities.append(prob_a * prob_b / 24)
    return np.asarray(win_vectors), np.asarray(probabilities)


def _synthetic(scenario: int, n: int, completion: float, strengths: np.ndarray) -> dict:
    known_wins, masses = _enumerate_shuffle(completion, strengths)
    np.testing.assert_allclose(masses.sum(), 1, rtol=0, atol=2e-15)
    truth = masses @ known_wins
    low, high = interval_grid(n)
    draws = np.empty((REPEATS, 4), dtype=np.int64)
    for repeat in range(REPEATS):
        rng = np.random.Generator(
            np.random.PCG64DXSM(np.random.SeedSequence((SEED, scenario, repeat)))
        )
        tables = PERMUTATIONS[rng.integers(0, 24, size=n)].reshape(n, 2, 2)
        left = tables[..., 0]
        right = tables[..., 1]
        is_complete = rng.random((n, 2)) < completion
        left_wins = rng.random((n, 2)) * (strengths[left] + strengths[right]) < strengths[left]
        winners = np.where(left_wins, left, right)[is_complete]
        draws[repeat] = np.bincount(winners, minlength=4)

    covered = ((low[draws] <= truth) & (truth <= high[draws])).mean(axis=0)
    exact = np.asarray([coverage(n, p, (low, high)) for p in truth])
    coverage_mcse = np.sqrt(exact * (1 - exact) / REPEATS)
    rate_mcse = np.sqrt(truth * (1 - truth) / (n * REPEATS))
    assert np.all(np.abs(covered - exact) <= 4 * coverage_mcse + 1 / REPEATS)
    rate_mean = draws.mean(axis=0) / n
    assert np.all(np.abs(rate_mean - truth) <= 4 * rate_mcse)
    summary = {
        "n": n,
        "repeats": REPEATS,
        "marginal_truth": truth.tolist(),
        "observed_rate": rate_mean.tolist(),
        "rate_mcse": rate_mcse.tolist(),
        "exact_coverage": exact.tolist(),
        "observed_coverage": covered.tolist(),
        "coverage_mcse": coverage_mcse.tolist(),
    }
    if scenario == 0:
        for wins in (0, 1):
            expected = np.asarray(binom.pmf(wins, n, truth))
            observed = (draws == wins).mean(axis=0)
            mcse = np.sqrt(expected * (1 - expected) / REPEATS)
            assert np.all(np.abs(expected - observed) <= 4 * mcse + 1 / REPEATS)
            summary[f"{wins}_win_frequency"] = {
                "expected": expected.tolist(),
                "observed": observed.tolist(),
                "mcse": mcse.tolist(),
            }
    else:
        for sign, name in ((1, "sum"), (-1, "difference")):
            values = known_wins[:, 0] + sign * known_wins[:, 1]
            centered = values - masses @ values
            variance = float(masses @ centered**2)
            fourth = float(masses @ centered**4)
            mean_variance = variance / n
            mean_fourth = (fourth + 3 * (n - 1) * variance**2) / n**3
            mcse = math.sqrt(
                (mean_fourth - (REPEATS - 3) / (REPEATS - 1) * mean_variance**2) / REPEATS
            )
            measured = float(np.var((draws[:, 0] + sign * draws[:, 1]) / n, ddof=1))
            omitted_covariance = float((truth[:2] * (1 - truth[:2])).sum() / n)
            assert abs(measured - mean_variance) <= 4 * mcse
            assert abs(omitted_covariance - mean_variance) > 4 * mcse
            summary[name] = {
                "expected_variance": mean_variance,
                "observed_variance": measured,
                "variance_mcse": mcse,
                "variance_ignoring_covariance": omitted_covariance,
            }
    return summary


def main() -> None:
    start = perf_counter()
    max_error = 0.0
    exact_log = {}
    for n, interior in ((20, 10), (100, 20), (4_300, 1_290)):
        low, high = interval_grid(n)
        for wins in (0, 1, interior, n - 1, n):
            reference = interval_reference(wins, n)
            max_error = max(
                max_error, abs(low[wins] - reference[0]), abs(high[wins] - reference[1])
            )
        points = (0.0, 1 / (10 * n), 1 / n, 1 / 4300, 0.1, 0.3, 0.5)
        exact = {
            p: coverage(n, p, (low, high))
            for p in sorted(set(points + tuple(1 - p for p in points)))
        }
        assert all(0.95 - 2e-12 <= mass <= 1 + 2e-12 for mass in exact.values())
        counts = np.arange(n + 1)
        for p, mass in exact.items():
            accepted = (binom.sf(counts - 1, n, p) >= 0.025) & (binom.cdf(counts, n, p) >= 0.025)
            assert abs(mass - math.fsum(binom.pmf(counts[accepted], n, p))) <= 2e-12
        exact_log[n] = exact
    assert max_error <= 2e-12
    empty = _marginal_win_intervals(np.array([0]), np.array([0]), qualified=True)
    assert empty["attempted_win_interval_status"][0] == "no_exposure"
    assert np.isnan(empty["attempted_win_ci_low"][0]) and np.isnan(
        empty["attempted_win_ci_high"][0]
    )
    assert interval_grid(4300)[1][0] > 0

    rare = _synthetic(0, 4_300, 2 / 4_300, np.ones(4))
    moderate = _synthetic(1, 100, 0.8, np.array([1.0, 2.0, 4.0, 8.0]))
    print(
        json.dumps(
            {
                "maximum_endpoint_error": max_error,
                "exact_coverage": exact_log,
                "rare_shuffled_tournament": rare,
                "moderate_shuffled_tournament": moderate,
                "seconds": perf_counter() - start,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
