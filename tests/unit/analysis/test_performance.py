from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import farkle.analysis.performance as performance_module
from farkle.analysis.all_player_metrics import all_player_batch_schema
from farkle.analysis.performance import (
    _across_k_estimates,
    _estimate_one_k,
    _joint_batch_resampling,
    _pareto_membership,
    _read_batch_metrics,
    build_canonical_performance,
)
from farkle.config import AppConfig, ArtifactScope, IOConfig, SimConfig
from farkle.utils.artifact_contract import (
    make_artifact_sidecar,
    sha256_file,
    sidecar_path,
    validate_artifact_sidecar,
)
from farkle.utils.artifacts import write_parquet_artifact_atomic
from farkle.utils.parallel import ResourceSafetyError, process_tree_rss_bytes
from farkle.utils.stage_completion import stage_done_path


def _cfg(tmp_path: Path) -> AppConfig:
    cfg = AppConfig(
        io=IOConfig(results_dir_prefix=tmp_path / "results"),
        sim=SimConfig(seed=11, n_players_list=[2, 4, 12]),
    )
    cfg.screening.delta_across_k = 0.03
    cfg.screening.practical_delta_by_k = {2: 0.03, 4: 0.03, 12: 0.03}
    cfg.screening.bootstrap_replicates = 40
    cfg.screening.candidate_contribution_size = 1
    cfg.screening.controls = [2]
    return cfg


def _metric_row(k: int, batch: int, strategy: int, wins: int, exposures: int) -> dict[str, object]:
    row: dict[str, object] = {field.name: 0 for field in all_player_batch_schema()}
    row.update(
        {
            "root_seed": 11,
            "k": k,
            "deterministic_batch_id": batch,
            "strategy": strategy,
            "raw_player_game_exposures": exposures,
            "raw_completed_player_game_exposures": exposures,
            "raw_safety_limit_player_game_exposures": 0,
            "raw_wins": wins,
            "raw_losses": exposures - wins,
        }
    )
    for name in (
        "turn_return_turn_weighted",
        "turn_return_game_weighted_exact",
        "turn_return_round_proxy",
        "round_proxy_gap",
        "round_proxy_relative_gap",
        "turn_round_mismatch_prevalence",
    ):
        row[name] = None
    return row


def _write_batch_metrics(cfg: AppConfig, k: int, rows: list[dict[str, object]]) -> None:
    path = cfg.metrics_all_player_batch_path(k)
    table = pa.Table.from_pylist(rows, schema=all_player_batch_schema())
    sidecar = make_artifact_sidecar(
        cfg,
        path,
        producer="test",
        scope=ArtifactScope.BY_K,
        source_scope=ArtifactScope.BY_K,
        operation="aggregate_player_batch_statistics",
        conditioning="all_attempted_player_game_exposures_safety_limit_is_loss",
        player_counts=[k],
        required_player_counts=[k],
        missing_cell_policy="fail",
    )
    write_parquet_artifact_atomic(table, path, sidecar=sidecar)


def _input_rows(k: int) -> list[dict[str, object]]:
    values = {
        2: {1: (60, 80), 2: (45, 35)},
        4: {1: (30, 40), 2: (20, 20)},
        12: {1: (13, 14), 2: (8, 9)},
    }
    rows = [
        _metric_row(k, batch, strategy, values[k][strategy][batch], 100)
        for batch in (0, 1)
        for strategy in (1, 2)
    ]
    if k == 2:
        rows.extend((_metric_row(k, 0, 3, 50, 100), _metric_row(k, 1, 3, 0, 0)))
    return rows


def _write_inputs(
    cfg: AppConfig, *, replacements: dict[int, list[dict[str, object]]] | None = None
) -> None:
    replacements = replacements or {}
    for k in cfg.sim.n_players_list:
        rows = replacements[k] if k in replacements else _input_rows(k)
        _write_batch_metrics(cfg, k, rows)


def test_canonical_performance_estimators_and_support_contract(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _write_inputs(cfg)

    artifacts = build_canonical_performance(cfg)

    by_k = {
        k: pq.read_table(path).to_pandas()
        for k, path in zip((2, 4, 12), artifacts.by_k, strict=True)
    }
    for k, frame in by_k.items():
        assert frame["chance_baseline"].unique().tolist() == pytest.approx([1 / k])
        assert frame["practical_delta_by_k"].unique().tolist() == pytest.approx([0.03])
        assert bool((frame["raw_exposures"] > 0).all())
        assert frame["attempted_win_interval_status"].eq("model_unverified").all()
        assert frame[["attempted_win_ci_low", "attempted_win_ci_high"]].isna().all().all()
    k2_strategy1 = by_k[2].set_index("strategy").loc[1]
    assert cast(float, k2_strategy1["win_rate"]) == pytest.approx(0.7)
    assert cast(float, k2_strategy1["chance_delta"]) == pytest.approx(0.2)
    assert cast(float, k2_strategy1["batch_mcse"]) == pytest.approx(0.1)

    across = pq.read_table(artifacts.across_k).to_pandas().set_index("strategy")
    expected_score = (0.2 + 0.10 + ((27 / 200) - 1 / 12)) / 3
    assert cast(float, across.loc[1, "equal_k_score"]) == pytest.approx(expected_score)
    assert cast(float, across.loc[1, "practical_delta_across_k"]) == pytest.approx(0.03)
    expected_mcse = ((0.1**2 + 0.05**2 + 0.005**2) / 9) ** 0.5
    assert cast(float, across.loc[1, "equal_k_mcse"]) == pytest.approx(expected_mcse)
    assert pd.isna(across.loc[2, "equal_k_mcse"])
    assert pd.isna(across.loc[2, "equal_k_interval_low"])
    assert across.loc[2, "batch_precision_status"] == "unavailable_component"
    assert cast(bool, across.loc[1, "pareto_member"])
    assert cast(bool, across.loc[1, "maximin_leader"])
    assert cast(int, across.loc[1, "worst_k"]) == 12
    assert not cast(bool, across.loc[3, "complete_support"])
    assert cast(bool, pd.isna(across.loc[3, "equal_k_score"]))

    bootstrap = pq.read_table(artifacts.bootstrap).to_pandas().set_index("strategy")
    assert bootstrap.loc[1, "top_n_inclusion_probability"] == pytest.approx(1.0)
    assert bootstrap.loc[1, "shortlist_inclusion_probability"] == pytest.approx(1.0)
    contrasts = pq.read_table(artifacts.control_contrasts).to_pandas()
    observed = contrasts.loc[contrasts["strategy"] == 1].iloc[0]
    assert observed["observed_equal_k_contrast"] == pytest.approx(
        cast(float, across.loc[1, "equal_k_score"]) - cast(float, across.loc[2, "equal_k_score"])
    )

    player_count = pq.read_table(artifacts.player_count_effects).to_pandas()
    assert len(player_count) == 18
    effects = player_count.loc[
        player_count["diagnostic_type"].eq("strategy_k_chance_relative_log_odds")
    ]
    assert set(effects["strategy"].astype(int)) == {1, 2}
    assert effects["effect_available"].all()
    assert np.isfinite(effects["chance_relative_log_odds"]).all()
    assert set(player_count["declared_k_method"]) == {"equal-k"}

    validate_artifact_sidecar(
        artifacts.across_k,
        expected={
            "scope": "across_k",
            "operation": "equal_k_mean",
            "k_aggregation_method": "equal_k",
        },
    )
    validate_artifact_sidecar(
        artifacts.player_count_effects,
        expected={
            "scope": "diagnostics",
            "operation": "calculate_player_count_effect_diagnostics",
            "k_aggregation_method": "equal_k",
        },
    )


def test_player_count_boundary_log_odds_are_unavailable(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    rows = [
        _metric_row(2, batch, strategy, wins, 100)
        for batch in (0, 1)
        for strategy, wins in ((1, 100), (2, 40))
    ]
    _write_inputs(cfg, replacements={2: rows})

    artifacts = build_canonical_performance(cfg)
    diagnostics = pq.read_table(artifacts.player_count_effects).to_pandas()
    boundary = diagnostics.loc[
        diagnostics["diagnostic_type"].eq("strategy_k_chance_relative_log_odds")
        & diagnostics["k"].eq(2)
        & diagnostics["strategy"].eq(1)
    ].iloc[0]

    assert not bool(boundary["effect_available"])
    assert pd.isna(boundary["chance_relative_log_odds"])
    assert boundary["unavailable_reason"] == "boundary_win_rate_log_odds_unavailable"


def test_joint_batch_resampling_is_coordinate_deterministic(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg.screening.controls = []
    _write_inputs(cfg)
    artifacts = build_canonical_performance(cfg)
    first = pq.read_table(artifacts.bootstrap).to_pandas()
    contrast_table = pq.read_table(artifacts.control_contrasts)
    assert contrast_table.num_rows == 0
    assert "control_strategy" in contrast_table.schema.names

    build_canonical_performance(cfg, force=True)
    second = pq.read_table(artifacts.bootstrap).to_pandas()

    pd.testing.assert_frame_equal(first, second)


def test_declared_zero_exposure_batch_is_excluded_without_changing_estimate(
    tmp_path: Path,
) -> None:
    baseline_cfg = _cfg(tmp_path / "baseline")
    baseline_cfg.screening.controls = []
    _write_inputs(baseline_cfg)
    baseline = build_canonical_performance(baseline_cfg)
    baseline_k4 = pq.read_table(baseline.by_k[1]).to_pandas().set_index("strategy")

    cfg = _cfg(tmp_path / "declared_zero")
    cfg.screening.controls = []
    rows = _input_rows(4)
    rows.extend(_metric_row(4, 2, strategy, 0, 0) for strategy in (1, 2))
    _write_inputs(cfg, replacements={4: rows})
    updated = build_canonical_performance(cfg)
    updated_k4 = pq.read_table(updated.by_k[1]).to_pandas().set_index("strategy")

    for strategy in (1, 2):
        assert updated_k4.loc[strategy, "win_rate"] == pytest.approx(
            baseline_k4.loc[strategy, "win_rate"]
        )
        assert updated_k4.loc[strategy, "raw_declared_batches"] == 3
        assert updated_k4.loc[strategy, "raw_batches"] == 2
        assert updated_k4.loc[strategy, "excluded_zero_exposure_batch_cells"] == 1

    assert updated_k4.loc[1, "batch_mcse"] == pytest.approx(baseline_k4.loc[1, "batch_mcse"])
    assert pd.isna(baseline_k4.loc[2, "batch_mcse"])
    assert pd.isna(updated_k4.loc[2, "batch_mcse"])


def test_partial_zero_exposure_cell_is_recorded_and_joint_vector_is_excluded(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path)
    cfg.screening.controls = []
    rows = _input_rows(4)
    replacement = _metric_row(4, 1, 2, 0, 0)
    rows = [
        replacement if row["deterministic_batch_id"] == 1 and row["strategy"] == 2 else row
        for row in rows
    ]
    rows.extend(
        [
            _metric_row(4, 2, 1, 35, 100),
            _metric_row(4, 2, 2, 25, 100),
        ]
    )
    _write_inputs(cfg, replacements={4: rows})

    artifacts = build_canonical_performance(cfg)
    k4 = pq.read_table(artifacts.by_k[1]).to_pandas().set_index("strategy")

    assert k4.loc[2, "raw_declared_batches"] == 3
    assert k4.loc[2, "raw_batches"] == 2
    assert k4.loc[2, "excluded_zero_exposure_batch_cells"] == 1
    assert pq.read_table(artifacts.bootstrap).num_rows == 2


def test_missing_strategy_batch_cell_fails_instead_of_becoming_implicit_zero(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path)
    rows = [
        row
        for row in _input_rows(4)
        if not (row["deterministic_batch_id"] == 1 and row["strategy"] == 2)
    ]
    _write_inputs(cfg, replacements={4: rows})

    with pytest.raises(ValueError, match="missing declared rectangular strategy/batch cells"):
        build_canonical_performance(cfg)


def test_pareto_membership_preserves_tradeoffs_and_exact_ties() -> None:
    values = np.asarray(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.5, 0.5],
            [0.4, 0.4],
            [1.0, 0.0],
        ]
    )
    strategies = np.asarray([1, 2, 3, 4, 5])

    assert _pareto_membership(values, strategies).tolist() == [True, True, True, False, True]


def test_compact_matrix_and_resampling_match_legacy_small_fixture(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _write_inputs(cfg)
    required_k = sorted(cfg.sim.n_players_list)
    frames = {k: _read_batch_metrics(cfg.metrics_all_player_batch_path(k), k) for k in required_k}
    estimates = {
        k: _estimate_one_k(
            frames[k],
            k,
            cfg.screening.resolution_delta,
            float(cast(dict[int, float], cfg.screening.practical_delta_by_k)[k]),
        )
        for k in required_k
    }
    reference_across, strategies, _vectors = _across_k_estimates(
        estimates, required_k, cast(float, cfg.screening.delta_across_k)
    )
    expected_bootstrap, expected_contrasts = _joint_batch_resampling(
        cfg, frames, reference_across, strategies, required_k
    )

    artifacts = build_canonical_performance(cfg)
    actual_bootstrap = pq.read_table(artifacts.bootstrap).to_pandas()
    actual_contrasts = pq.read_table(artifacts.control_contrasts).to_pandas()
    pd.testing.assert_frame_equal(expected_bootstrap, actual_bootstrap, check_dtype=False)
    pd.testing.assert_frame_equal(expected_contrasts, actual_contrasts, check_dtype=False)
    for path in artifacts.batch_matrices:
        matrix = np.load(path, mmap_mode="r", allow_pickle=False)
        assert isinstance(matrix, np.memmap)
        assert matrix.dtype.names == (
            "root_seed",
            "deterministic_batch_id",
            "strategy",
            "raw_wins",
            "raw_player_game_exposures",
            "raw_completed_player_game_exposures",
            "raw_safety_limit_player_game_exposures",
            "raw_losses",
        )
        assert matrix.ndim == 2
        del matrix
        sidecar = json.loads(sidecar_path(path).read_text(encoding="utf-8"))
        assert sidecar["artifact"]["format_identity"]["media_type"] == "application/x-npy"
        assert sidecar["artifact"]["format_identity"]["structural_schema_sha256"]


def test_bootstrap_worker_and_range_size_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path)
    cfg.screening.bootstrap_replicates = 120
    cfg.analysis.n_jobs = 1
    _write_inputs(cfg)
    serial = build_canonical_performance(cfg)
    serial_bootstrap = pq.read_table(serial.bootstrap).to_pandas()
    serial_contrasts = pq.read_table(serial.control_contrasts).to_pandas()

    monkeypatch.setattr(performance_module, "_BOOTSTRAP_RANGE_SIZE", 100)
    cfg.analysis.n_jobs = 2
    cfg.analysis.mp_start_method = "spawn"
    parallel = build_canonical_performance(cfg, force=True)
    pd.testing.assert_frame_equal(serial_bootstrap, pq.read_table(parallel.bootstrap).to_pandas())
    pd.testing.assert_frame_equal(
        serial_contrasts, pq.read_table(parallel.control_contrasts).to_pandas()
    )


def test_corrupt_bootstrap_range_is_rebuilt_while_valid_range_is_reused(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg.screening.bootstrap_replicates = 120
    _write_inputs(cfg)
    build_canonical_performance(cfg)
    range_dir = cfg.performance_bootstrap_ranges_dir() / "units"
    ranges = sorted(range_dir.glob("*.npy"))
    assert len(ranges) == 3
    valid_hash = sha256_file(ranges[0])
    valid_mtime = ranges[0].stat().st_mtime_ns
    ranges[1].write_bytes(b"corrupt")
    stage_done_path(cfg.metrics_stage_dir, "canonical_performance").unlink()

    resumed = build_canonical_performance(cfg)
    assert sha256_file(ranges[0]) == valid_hash
    assert ranges[0].stat().st_mtime_ns == valid_mtime
    assert np.load(ranges[1], mmap_mode="r", allow_pickle=False).shape[0] == 50
    assert pq.read_table(resumed.bootstrap).num_rows == 2
    assert any((cfg.performance_bootstrap_ranges_dir() / "quarantine").iterdir())


def test_interrupted_bootstrap_never_publishes_partial_final(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path)
    cfg.screening.bootstrap_replicates = 120
    cfg.analysis.n_jobs = 1
    _write_inputs(cfg)
    original = performance_module._BootstrapRangeWriter.__call__

    def interrupt(writer, unit, path):
        if int(unit.key[0]) >= 50:
            raise RuntimeError("synthetic bootstrap interruption")
        return original(writer, unit, path)

    with monkeypatch.context() as scoped:
        scoped.setattr(performance_module._BootstrapRangeWriter, "__call__", interrupt)
        with pytest.raises(RuntimeError, match="synthetic bootstrap interruption"):
            build_canonical_performance(cfg)
    assert not cfg.performance_bootstrap_path().exists()
    assert not (cfg.performance_bootstrap_ranges_dir() / "partition_manifest.jsonl").exists()

    completed = build_canonical_performance(cfg)
    assert pq.read_table(completed.bootstrap).num_rows == 2


def test_performance_fails_before_rss_abort_and_publishes_no_bootstrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path)
    _write_inputs(cfg)

    class AbortingGuard:
        peak_rss_bytes = 949 * 1024 * 1024

        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def check_before_schedule(self, *, force: bool = False) -> int:
            raise ResourceSafetyError("synthetic performance RSS abort")

    monkeypatch.setattr(performance_module, "ProcessTreeMemoryGuard", AbortingGuard)
    with pytest.raises(ResourceSafetyError, match="synthetic performance RSS abort"):
        build_canonical_performance(cfg)
    assert not cfg.performance_bootstrap_path().exists()


def test_max_configured_k_and_bootstrap_count_stay_under_process_tree_ceiling(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(
        io=IOConfig(results_dir_prefix=tmp_path / "stress"),
        sim=SimConfig(seed=11, n_players_list=[12]),
    )
    cfg.screening.practical_delta_by_k = {12: 0.03}
    cfg.screening.delta_across_k = 0.03
    cfg.screening.bootstrap_replicates = 2_000
    cfg.screening.candidate_contribution_size = 8
    cfg.screening.controls = []
    cfg.analysis.n_jobs = 2
    cfg.analysis.mp_start_method = "spawn"
    cfg.resources.stage_batch_bytes["performance"] = 64 * 1024
    rows = [
        _metric_row(12, batch, strategy, (batch * 7 + strategy * 3) % 40, 100)
        for batch in range(100)
        for strategy in range(1, 9)
    ]
    _write_batch_metrics(cfg, 12, rows)

    artifacts = build_canonical_performance(cfg)
    assert pq.read_table(artifacts.bootstrap).column("bootstrap_replicates")[0].as_py() == 2_000
    assert process_tree_rss_bytes() < cfg.resources.aggregate_memory_hard_limit_mb * 1024 * 1024
