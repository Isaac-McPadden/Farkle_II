from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tests.helpers.rare_event_calibration import coverage, interval_grid, interval_reference

from farkle.analysis.performance import (
    _BATCH_MATRIX_DTYPE,
    _estimate_one_k,
    _estimate_one_k_matrix,
    _MarginalTrialDesign,
)
from farkle.analysis.root_stability import (
    RootBatchCell,
    _attach_root_precision,
    _estimate_k,
    _estimate_matrix_cells,
    _joint_reference_tables,
    _safe_standardized,
)
from farkle.config import AppConfig


@pytest.mark.parametrize("n,wins", [(20, 0), (20, 1), (20, 19), (20, 20), (4300, 1290)])
def test_exact_bounds_against_binomial_tail_inversion(n: int, wins: int) -> None:
    low, high = interval_grid(n)
    assert (low[wins], high[wins]) == pytest.approx(interval_reference(wins, n), rel=0, abs=2e-12)


def test_rare_event_coverage_witness() -> None:
    bounds = interval_grid(4300)
    assert coverage(4300, 1 / 4300, bounds) == pytest.approx(0.9810261025691672)
    assert coverage(4300, 1 - 1 / 4300, bounds) == pytest.approx(0.9810261025691672)


def _batch_fixture(tmp_path: Path, *, absent: bool) -> tuple[pd.DataFrame, Path]:
    matrix = np.zeros((2, 4), dtype=_BATCH_MATRIX_DTYPE)
    matrix["root_seed"] = 11
    matrix["strategy"] = (1, 2, 3, 4)
    matrix["deterministic_batch_id"] = [[0], [1]]
    matrix["raw_player_game_exposures"] = 2150
    if absent:
        matrix["raw_player_game_exposures"][:, 3] = 0
    matrix["raw_wins"] = [[0, 1, 2150, 0], [0, 0, 2150, 0]]
    matrix["raw_safety_limit_player_game_exposures"][:, 0] = 2
    matrix["raw_completed_player_game_exposures"] = (
        matrix["raw_player_game_exposures"] - matrix["raw_safety_limit_player_game_exposures"]
    )
    matrix["raw_losses"] = matrix["raw_player_game_exposures"] - matrix["raw_wins"]
    path = tmp_path / "cell.npy"
    np.save(path, matrix, allow_pickle=False)
    return pd.DataFrame.from_records(matrix.reshape(-1)), path


@pytest.mark.parametrize("absent", [False, True])
def test_scalar_compact_and_root_precision_preserve_support(tmp_path: Path, absent: bool) -> None:
    frame, matrix = _batch_fixture(tmp_path, absent=absent)
    design = _MarginalTrialDesign(11, 2, 2150, 4)
    scalar = _estimate_one_k(frame, 2, 0.1, 0.03, marginal_design=design)
    compact = _estimate_one_k_matrix(
        matrix, 2, 0.1, 0.03, max_batch_bytes=1024, marginal_design=design
    )
    pd.testing.assert_frame_equal(scalar, compact, check_dtype=False)
    assert compact.loc[0, "win_rate"] == 0.0
    assert compact.loc[0, "raw_attempted_exposures"] == 4300
    assert compact.loc[0, "raw_completed_exposures"] == 4296
    assert compact.loc[0, "batch_precision_status"] == "degenerate_batches"
    assert pd.isna(compact.loc[0, "batch_interval_high"])
    assert pd.isna(compact.loc[2, "batch_mcse"])
    assert compact.loc[1, "batch_precision_status"] == "diagnostic"
    if absent:
        assert compact.loc[3, "attempted_win_interval_status"] == "no_exposure"
        assert pd.isna(compact.loc[3, "win_rate"])
        assert compact.loc[0, "attempted_win_interval_status"] == "model_unverified"
        assert pd.isna(compact.loc[0, "attempted_win_ci_high"])
    else:
        assert compact["attempted_win_interval_status"].eq("exact_binomial").all()
        assert compact.loc[0, "attempted_win_ci_high"] == pytest.approx(
            interval_reference(0, 4300)[1]
        )
        assert compact.loc[2, "attempted_win_ci_high"] == 1.0

    scope = {"k": 2, "estimate_scope": "root_11", "root_seed": 11, "practical_delta": 0.03}
    root_scalar = _estimate_k(frame, **scope)
    root_matrix = _estimate_matrix_cells(
        AppConfig(), [RootBatchCell(11, 2, matrix, matrix)], **scope
    )
    pd.testing.assert_frame_equal(root_scalar[root_matrix.columns], root_matrix, check_dtype=False)
    pooled = _estimate_matrix_cells(
        AppConfig(),
        [RootBatchCell(11, 2, matrix, matrix), RootBatchCell(22, 2, matrix, matrix)],
        k=2,
        estimate_scope="combined_roots",
        root_seed=None,
        practical_delta=0.03,
    )
    root_table = pd.concat([root_matrix, pooled], ignore_index=True)
    publication = tmp_path / "performance.parquet"
    compact.to_parquet(publication, index=False)
    _attach_root_precision(root_table, 11, 2, publication)
    assert root_table.loc[4, "attempted_win_interval_status"] == "combined_roots"
    assert pd.isna(root_table.loc[4, "attempted_win_ci_high"])
    assert (
        root_table.loc[0, "attempted_win_interval_status"]
        == compact.loc[0, "attempted_win_interval_status"]
    )
    root_table.loc[0, "raw_wins"] = 99
    with pytest.raises(ValueError, match="counts disagree"):
        _attach_root_precision(root_table, 11, 2, publication)


def test_degenerate_standardization_is_unavailable() -> None:
    assert _safe_standardized(0.0, 0.0) is None
    assert _safe_standardized(0.01, 0.0) is None
    assert _safe_standardized(0.01, None) is None
    assert _safe_standardized(0.01, 0.02) == pytest.approx(0.5)


def test_joint_reference_does_not_turn_missing_or_degenerate_precision_into_decisions() -> None:
    discrepancies = pd.DataFrame({"standardized_discrepancy": [0.0, np.nan, -3.0]})
    table, summary = _joint_reference_tables(
        discrepancies, np.array([0.1, 0.8, 1.0]), (11, 22), 0.05
    )
    assert table["joint_bootstrap_exceedance_frequency"].dropna().tolist() == [1.0, 0.25]
    assert table["exceeds_joint_reference_quantile"].dropna().tolist() == [False, True]
    assert pd.isna(table.loc[1, "joint_bootstrap_exceedance_frequency"])
    assert summary.loc[0, "estimands_without_standardization"] == 1

    table, summary = _joint_reference_tables(discrepancies, np.zeros(3), (11, 22), 0.05)
    assert table["exceeds_joint_reference_quantile"].isna().all()
    assert table["joint_bootstrap_exceedance_frequency"].isna().all()
    assert summary.loc[0, "joint_reference_status"] == "degenerate_joint_reference"
    assert summary.loc[0, "maximum_absolute_standardized_discrepancy"] == 3.0


def test_exact_joint_resampling_variance_requires_whole_shuffle_vectors() -> None:
    # Two seats share a table. Each can win or both can lose on a safety stop.
    vectors = np.array([[1, 0], [0, 1], [0, 0]])
    indices = np.asarray(list(product(range(3), repeat=3)))
    paired = vectors[indices].mean(axis=1)
    separate = np.asarray(list(product(paired[:, 0], paired[:, 1])))
    assert np.var(paired.sum(axis=1)) == pytest.approx(2 / 27)
    assert np.var(np.diff(paired, axis=1)) == pytest.approx(2 / 9)
    assert np.var(separate.sum(axis=1)) == pytest.approx(4 / 27)
    assert np.var(np.diff(separate, axis=1)) == pytest.approx(4 / 27)
