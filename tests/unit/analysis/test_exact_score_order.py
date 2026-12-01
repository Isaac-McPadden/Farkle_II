from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest

from farkle.analysis.candidate_family import _rank_contribution, _top_set
from farkle.analysis.performance import (
    _BATCH_MATRIX_DTYPE,
    _across_k_estimates,
    _BootstrapRangeWriter,
    _estimate_one_k,
    _exact_order,
    _exact_weighted_keys,
)
from farkle.analysis.root_stability import _estimate_across_k, _rank_map
from farkle.analysis.structure_agreement import _correlation, _preference
from farkle.analysis.structure_reporting import _robustness, _screening_leaders
from farkle.utils.artifact_contract import ArtifactSidecar
from farkle.utils.partitioned_stage import PartitionedUnit


def _cell(k: int, counts: dict[int, tuple[int, int]]) -> pd.DataFrame:
    frame = pd.DataFrame(
        [
            {
                "strategy": strategy,
                "root_seed": 11,
                "deterministic_batch_id": 0,
                "raw_wins": wins,
                "raw_player_game_exposures": n,
                "raw_completed_player_game_exposures": n,
                "raw_safety_limit_player_game_exposures": 0,
                "raw_losses": n - wins,
            }
            for strategy, (wins, n) in counts.items()
        ]
    )
    return _estimate_one_k(frame, k, 0.1, 0.03)


def test_exact_ranks_carry_through_a_tied_admission_cutoff_and_report() -> None:
    large = 10**17
    counts = {
        2: {10: (2, 6), 99: (large // 3 + 1, large - 1), 2: (1, 2)},
        3: {10: (3, 6), 99: (1, 2), 2: (1, 3)},
        5: {10: (0, 4), 99: (0, 1), 2: (0, 2)},
    }
    by_k = {k: _cell(k, outcomes) for k, outcomes in counts.items()}
    oracle = {
        strategy: sum(
            (Fraction(*outcomes[strategy]) - Fraction(1, k) for k, outcomes in counts.items()),
            Fraction(),
        )
        / len(counts)
        for strategy in (2, 10, 99)
    }
    assert oracle[2] == oracle[10] < oracle[99]
    assert float(oracle[2]) == float(oracle[99])
    for ks in ([2, 3, 5], [5, 3, 2]):
        performance, _, _ = _across_k_estimates(by_k, ks, 0.03)
        root = _estimate_across_k(
            by_k,
            required_k=ks,
            weights=dict.fromkeys(ks, 1 / 3),
            exact_weights=(Fraction(1, 3),) * 3,
            estimate_scope="root_11",
            root_seed=11,
            practical_delta=0.03,
        )
        assert _rank_map(root) == _rank_map(performance) == {2: 2, 10: 3, 99: 1}
        assert (
            _rank_map(root, tied=True) == _rank_map(performance, tied=True) == {2: 2, 10: 2, 99: 1}
        )
        contribution = _rank_contribution(
            performance.iloc[::-1],
            score_column="equal_k_score",
            label="count fixture",
            sidecar=cast(ArtifactSidecar, None),
        )
        assert contribution.ordered == [99, 2, 10]
        assert _top_set(contribution, 2) == {2, 99}
        assert _screening_leaders(performance, "equal_k_score")[0] == ["99"]

    shared = pd.DataFrame(
        {
            "strategy": ["10", "2"],
            "score_order_position": [2, 1],
            "score_tied_rank": [1, 1],
            "score": [0.1, 0.1],
        }
    )
    assert _screening_leaders(shared, "score")[0] == ["2", "10"]
    assert (
        _robustness({"10": [Fraction(1, 10)], "2": [Fraction(2, 20)]})["maximin_descriptive_leader"]
        == "2"
    )


@pytest.mark.parametrize(
    "wins,exposures,weights",
    [
        ([[50, 12], [50, 12]], [[100, 20], [100, 20]], (Fraction(1, 2), Fraction(1, 2))),
        ([[80, 40], [10, 35]], [[100, 100], [100, 100]], (Fraction(1, 4), Fraction(3, 4))),
        ([[80, 40], [10, 35]], [[500, 500], [100, 100]], (Fraction(1, 2), Fraction(1, 2))),
    ],
)
def test_weighted_and_unequal_exposure_order_can_reverse_total_wins(wins, exposures, weights):
    truth = [
        sum((weight * Fraction(w, n) for w, n, weight in zip(ww, nn, weights, strict=True)))
        for ww, nn in zip(zip(*wins, strict=True), zip(*exposures, strict=True), strict=True)
    ]
    assert sum(row[0] for row in wins) > sum(row[1] for row in wins)
    assert truth[1] > truth[0]
    counts, support = np.array(wins, dtype=np.int64), np.array(exposures, dtype=np.int64)
    order = _exact_order(np.array([2, 10]), _exact_weighted_keys(counts, support, weights))
    assert order.tolist() == [1, 0]


def test_integer_coefficients_fall_back_before_overflow() -> None:
    n = 10**17
    wins = np.array([[n // 2, n // 2 + 1], [n // 2, n // 2]], dtype=np.int64)
    exposures = np.array([[n, n], [n + 1, n + 1]], dtype=np.int64)
    keys = _exact_weighted_keys(wins, exposures, (Fraction(1, 2), Fraction(1, 2)))
    assert keys[1] - keys[0] == Fraction(1, 2 * n)


def test_agreement_uses_tied_ranks_instead_of_id_order() -> None:
    membership = pd.DataFrame(
        {
            "scored_by_both_methods": [True, True, True],
            "win_rate_rank": [1, 2, 3],
            "win_rate_tied_rank": [1, 1, 3],
            "trueskill_rank": [2, 1, 3],
            "trueskill_tied_rank": [2, 1, 3],
        }
    )
    assert _preference(1, 1) is None
    assert _correlation(membership, "spearman") == pytest.approx(3**0.5 / 2)
    assert _correlation(membership, "kendall") == pytest.approx((2 / 3) ** 0.5)


def test_durable_bootstrap_retains_count_based_positions(tmp_path: Path) -> None:
    strategies = (2, 10, 99)
    n = 10**17
    paths = []
    # The k=3 and k=5 differences cancel exactly between IDs 2 and 10.
    for k, wins, exposures in (
        (2, (1, 3, n // 2 + 1), (2, 6, n)),
        (3, (2, 1, 2), (3, 3, 3)),
        (5, (0, 1, 0), (3, 3, 3)),
    ):
        matrix = np.zeros((1, len(strategies)), dtype=_BATCH_MATRIX_DTYPE)
        matrix["strategy"][0] = strategies
        matrix["root_seed"] = 11
        matrix["raw_wins"][0] = wins
        matrix["raw_player_game_exposures"][0] = exposures
        matrix["raw_completed_player_game_exposures"][0] = exposures
        matrix["raw_losses"][0] = np.array(exposures) - np.array(wins)
        path = tmp_path / f"matrix_{k}.npy"
        np.save(path, matrix, allow_pickle=False)
        paths.append(path)
    result = tmp_path / "range.npy"
    _BootstrapRangeWriter(tuple(paths), (2, 3, 5), strategies, 11, 1024)(
        PartitionedUnit((0, 2), "range.npy"), result
    )
    persisted = np.load(result, allow_pickle=False)
    assert persisted["position"].tolist() == [[2, 3, 1], [2, 3, 1]]
