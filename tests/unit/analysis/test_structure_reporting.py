from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from farkle.analysis.structure_reporting import (
    _claim_lines,
    _tournament_stability_summary,
    render_markdown,
    run,
)
from farkle.analysis.trueskill_screening import TRUESKILL_CONDITIONING
from farkle.config import AppConfig, ArtifactScope, IOConfig, ProfileConfig, SimConfig
from farkle.utils.artifact_contract import make_artifact_sidecar, validate_artifact_sidecar
from farkle.utils.artifacts import write_json_artifact_atomic, write_parquet_artifact_atomic
from farkle.utils.authenticated_contract import load_authenticated_sidecar
from farkle.utils.scientific_runtime import numerical_observation
from farkle.utils.stage_completion import stage_done_path


def _cfg(tmp_path: Path) -> AppConfig:
    from tests.helpers.artifact_sidecars import clean_test_code_identity

    cfg = AppConfig(
        io=IOConfig(results_dir_prefix=tmp_path / "results"),
        sim=SimConfig(seed=11, seed_list=[11], n_players_list=[2]),
        profile=ProfileConfig(purpose="integration"),
    )
    cfg._code_identity = clean_test_code_identity()
    cfg.screening.controls = [1]
    return cfg


def _write_frame(
    cfg: AppConfig,
    path: Path,
    frame: pd.DataFrame,
    *,
    scope: ArtifactScope,
    operation: str,
    player_counts: list[int] | None = None,
    k_aggregation_method: str = "none",
    conditioning: str = "unconditional",
    sources: tuple[Path, ...] = (),
) -> None:
    counts = player_counts or [2]
    sidecar = make_artifact_sidecar(
        cfg,
        path,
        producer="test",
        scope=scope,
        source_scope=scope,
        operation=operation,
        conditioning=conditioning,
        k_aggregation_method=k_aggregation_method,
        consistency_columns=frame.columns.tolist(),
        source_artifacts=list(sources),
        player_counts=counts,
        required_player_counts=counts,
        missing_cell_policy="fail",
        seed_scope="single_root",
    )
    write_parquet_artifact_atomic(
        pa.Table.from_pandas(frame, preserve_index=False),
        path,
        sidecar=sidecar,
    )


def _write_json(
    cfg: AppConfig,
    path: Path,
    payload: dict[str, Any],
    operation: str,
    *,
    sources: tuple[Path, ...] = (),
) -> None:
    sidecar = make_artifact_sidecar(
        cfg,
        path,
        producer="test",
        scope=ArtifactScope.H2H_2P,
        source_scope=ArtifactScope.H2H_2P,
        operation=operation,
        consistency_columns=list(payload),
        source_artifacts=list(sources),
        player_counts=[2],
        required_player_counts=[2],
        missing_cell_policy="fail",
        seed_scope="single_root",
    )
    write_json_artifact_atomic(payload, path, sidecar=sidecar)


def _publish_rng_inputs(cfg: AppConfig) -> None:
    from farkle.analysis.rng_evidence import metadata, publish
    from farkle.analysis.rng_monitor import monitor_schema

    evidence = {
        "root_seed": cfg.sim.seed,
        "required_ks": cfg.sim.n_players_list,
        "status": "insufficient_evidence",
        "coverage_complete": False,
        "statistical_warning_count": 0,
        "check_opportunities": 0,
        "exhaustive_status": "omitted_by_design",
        "applicability": {"blind_spots": []},
    }
    publish(cfg, cfg.rng_preflight_evidence_path(), evidence, [])
    publish(cfg, cfg.rng_monitor_coverage_path(), evidence, [])
    path = cfg.rng_production_monitor_path()
    table = pa.Table.from_pylist([], schema=monitor_schema())
    write_parquet_artifact_atomic(table, path, sidecar=metadata(cfg, path, [], table.schema.names))


def test_pair_report_resolves_evidence_from_owned_root_contexts(tmp_path):
    from farkle.analysis.structure_reporting import _rng_evidence_summary
    from farkle.orchestration.run_contexts import RootPairRunContext, SeedRunContext
    from farkle.orchestration.seed_utils import (
        prepare_seed_config,
        seed_pair_root,
        seed_pair_seed_root,
    )

    base = _cfg(tmp_path)
    pair = (11, 22)
    contexts = tuple(
        SeedRunContext.from_config(
            prepare_seed_config(
                base, seed=seed, base_results_dir=seed_pair_seed_root(base, pair, seed)
            )
        )
        for seed in pair
    )
    for context in contexts:
        _publish_rng_inputs(context.config)
    pair_context = RootPairRunContext.from_root_contexts(
        (contexts[0], contexts[1]), pair_root=seed_pair_root(base, pair)
    )
    summaries, sources = _rng_evidence_summary(pair_context.config, pair)
    assert [row["root_seed"] for row in summaries] == list(pair)
    assert sources == [
        path
        for context in contexts
        for path in (
            context.config.rng_preflight_evidence_path(),
            context.config.rng_monitor_coverage_path(),
            context.config.rng_production_monitor_path(),
        )
    ]


@numerical_observation()
def _publish_inputs(cfg: AppConfig) -> None:
    _publish_rng_inputs(cfg)
    from tests.helpers.task7_fixture import publish_task7_reporting_fixture
    from tests.helpers.task8_fixture import publish_task8_reporting_fixture

    publish_task7_reporting_fixture(cfg, include_authorization=False)
    family_hash = "f" * 64
    family = {
        "family_hash": family_hash,
        "candidate_count": 2,
        "root_seeds": [11],
        "controls": ["1"],
        "mandatory_diagnostics": [],
        "initial_cutoffs": {"win_rate": 2, "trueskill": 2},
        "final_cutoffs": {"win_rate": 2, "trueskill": 2},
        "admission_counts": {"shared_methods": 2},
        "projected_workload": {"unordered_pair_count": 1},
    }
    _write_json(cfg, cfg.h2h_candidate_family_manifest_path(), family, "candidate_family_freeze")
    membership = pd.DataFrame(
        {
            "strategy": ["1", "2"],
            "final_family": [True, True],
            "family_hash": [family_hash, family_hash],
        }
    )
    _write_frame(
        cfg,
        cfg.h2h_candidate_family_path(),
        membership,
        scope=ArtifactScope.H2H_2P,
        operation="candidate_family_freeze",
    )
    agreement = {
        "family_hash": family_hash,
        "final_contribution_overlap": {"intersection_count": 2, "jaccard": 1.0},
        "rank_agreement": {"spearman": 1.0, "kendall": 1.0},
        "admission_counts": {"final_family": 2},
        "selection_conditioned_h2h": {"unordered_pair_count": 1},
        "root_specific_h2h_stability": {"available": False},
    }
    _write_json(
        cfg,
        cfg.structure_agreement_summary_path(),
        agreement,
        "selection_conditioned_method_agreement",
    )
    inference = pd.DataFrame(
        {
            "family_hash": [family_hash],
            "pair_id": [0],
            "strategy_a": ["1"],
            "strategy_b": ["2"],
            "games_attempted": [100],
            "games_completed": [100],
            "games_safety_limit": [0],
            "replacement_attempt_count": [0],
            "completion_game_rate": [1.0],
            "completion_status": ["complete"],
            "pair_inferentially_viable": [True],
            "pair_operationally_viable": [True],
            "pair_claim_eligible": [True],
            "strategy_a_completion_rate": [1.0],
            "strategy_b_completion_rate": [1.0],
            "strategy_a_games_attempted": [100],
            "strategy_b_games_attempted": [100],
            "strategy_a_games_completed": [100],
            "strategy_b_games_completed": [100],
            "strategy_a_games_safety_limit": [0],
            "strategy_b_games_safety_limit": [0],
            "strategy_a_replacement_attempt_count": [0],
            "strategy_b_replacement_attempt_count": [0],
            "strategy_a_operationally_viable": [True],
            "strategy_b_operationally_viable": [True],
            "strategy_a_inferentially_viable": [True],
            "strategy_b_inferentially_viable": [True],
            "min_candidate_completion_rate": [0.99],
            "d_ab": [0.1],
            "ordinary_d_low": [0.08],
            "ordinary_d_high": [0.12],
            "simultaneous_d_low": [0.06],
            "simultaneous_d_high": [0.14],
            "holm_adjusted_p": [0.001],
            "decision_class": ["practical_dominance_a"],
            "holm_reject": [True],
            "practical_delta": [cfg.head2head.practical_delta],
            "delta_equivalence": [cfg.head2head.delta_equivalence],
            "statistical_advantage_a": [True],
            "statistical_advantage_b": [False],
            "practical_dominance_a": [True],
            "practical_dominance_b": [False],
            "equivalent": [False],
            "unresolved": [False],
            "nonviable": [False],
        }
    )
    _write_frame(
        cfg,
        cfg.h2h_pairwise_inference_path(),
        inference,
        scope=ArtifactScope.H2H_2P,
        operation="seat_adjusted_score_inference",
    )
    h2h_counts = pd.DataFrame(
        {
            "family_hash": [family_hash, family_hash],
            "pair_id": [0, 0],
            "strategy_a": ["1", "1"],
            "strategy_b": ["2", "2"],
            "root_seed": [11, 11],
            "order": [0, 1],
            "n_completed_required": [50, 50],
            "max_attempts": [100, 100],
            "games_attempted": [50, 50],
            "games_completed": [50, 50],
            "games_safety_limit": [0, 0],
            "replacement_attempt_count": [0, 0],
            "wins_a": [30, 30],
            "wins_b": [20, 20],
            "completion_status": ["complete", "complete"],
            "completion_game_rate": [1.0, 1.0],
            "safety_limit_game_rate": [0.0, 0.0],
        }
    )
    _write_frame(
        cfg,
        cfg.h2h_order_counts_path(),
        h2h_counts,
        scope=ArtifactScope.H2H_2P,
        operation="concatenate_root_order_blocks",
    )
    dominance = {
        "family_hash": family_hash,
        "practical_cycle_group_count": 0,
        "unique_best": "1",
        "unique_best_claim_permitted": True,
    }
    _write_json(
        cfg,
        cfg.h2h_dominance_summary_path(),
        dominance,
        "summarize_dominance_claims",
    )
    fronts = pd.DataFrame(
        {
            "strategy": ["1", "2"],
            "practical_front": [1, 2],
            "statistical_front": [1, 2],
            "practical_cycle_group": [None, None],
            "statistical_cycle_group": [None, None],
            "round_robin_mean_win_rate": [0.6, 0.4],
            "practical_net_wins": [1, -1],
            "tournament_screening_score": [0.1, 0.0],
        }
    )
    _write_frame(
        cfg,
        cfg.h2h_dominance_fronts_path(),
        fronts,
        scope=ArtifactScope.H2H_2P,
        operation="condensation_dag_fronts",
    )
    cycles = pd.DataFrame(
        columns=[
            "graph_type",
            "cycle_group",
            "cycle_size",
            "members_json",
            "strongest_internal_practical_winner",
            "strongest_internal_practical_loser",
            "strongest_internal_practical_distance",
            "weakest_internal_practical_winner",
            "weakest_internal_practical_loser",
            "weakest_internal_practical_distance",
            "representative_shortest_cycle_json",
        ]
    )
    _write_frame(
        cfg,
        cfg.h2h_cycle_groups_path(),
        cycles,
        scope=ArtifactScope.H2H_2P,
        operation="detect_strongly_connected_cycles",
    )
    root_agreement = pd.DataFrame(
        columns=[
            "pair_id",
            "agreement_available",
            "diagnostic_holm_decision_agreement",
            "effect_direction_agreement",
        ]
    )
    _write_frame(
        cfg,
        cfg.h2h_root_agreement_path(),
        root_agreement,
        scope=ArtifactScope.H2H_2P,
        operation="fixed_root_h2h_agreement_diagnostic",
    )
    across = pd.DataFrame(
        {
            "strategy": ["1", "2"],
            "complete_support": [True, True],
            "equal_k_score": [0.1, 0.0],
            "score_order_position": [1, 2],
            "score_tied_rank": [1, 2],
            "raw_attempted_exposures": [10, 10],
            "raw_completed_exposures": [10, 10],
            "raw_safety_limit_exposures": [0, 0],
            "safety_limit_exposure_rate": [0.0, 0.0],
        }
    )
    _write_frame(
        cfg,
        cfg.performance_across_k_path(),
        across,
        scope=ArtifactScope.ACROSS_K,
        operation="equal_k_mean",
        k_aggregation_method="equal_k",
    )
    trueskill = pd.DataFrame(
        {
            "strategy": ["1", "2"],
            "mean_percentile_rank": [1.0, 0.0],
            "complete_support": [True, True],
        }
    )
    _write_frame(
        cfg,
        cfg.trueskill_candidate_contribution_path(),
        trueskill,
        scope=ArtifactScope.ACROSS_K,
        operation="equal_k_percentile_mean",
        k_aggregation_method="equal_k",
        conditioning=TRUESKILL_CONDITIONING,
    )
    by_k = pd.DataFrame(
        {
            "root_seed": [11, 11],
            "strategy": ["1", "2"],
            "chance_delta": [0.1, 0.0],
            "raw_wins": [6, 5],
            "raw_attempted_exposures": [10, 10],
            "raw_completed_exposures": [10, 10],
            "raw_safety_limit_exposures": [0, 0],
        }
    )
    _write_frame(
        cfg,
        cfg.performance_by_k_path(2),
        by_k,
        scope=ArtifactScope.BY_K,
        operation="aggregate_performance_by_strategy",
    )

    # Close the synthetic plan before publishing its guide authorization witness.
    family_paths = (cfg.h2h_candidate_family_path(), cfg.h2h_candidate_family_manifest_path())
    _write_json(
        cfg,
        cfg.h2h_power_plan_path(),
        {
            "family_hash": family_hash,
            "candidate_count": 2,
            "unordered_pair_count": 1,
            "n_completed_required_per_root_order_block": 50,
            "total_completed_required": 100,
            "family_alpha": cfg.head2head.family_alpha,
            "target_power": cfg.head2head.target_power,
            "target_effect": cfg.head2head.practical_delta,
            "worst_scenario_achieved_power": 0.8,
        },
        "score_test_power_plan",
        sources=family_paths,
    )
    _write_frame(
        cfg,
        cfg.h2h_block_manifest_path(),
        pd.DataFrame({"family_hash": [family_hash], "pair_id": [0]}),
        scope=ArtifactScope.H2H_2P,
        operation="construct_pair_root_order_blocks",
        sources=family_paths,
    )
    publish_task8_reporting_fixture(cfg)


def test_behavior_report_labels_all_hot_dice_counts(tmp_path, monkeypatch):
    from tests.helpers import task8_fixture
    from tests.helpers.task7_fixture import publish_task7_reporting_fixture

    from farkle.analysis.behavior_reporting import task7_markdown, task7_summary

    # Exercise the authenticated behavior report independently of the H2H fixture.
    monkeypatch.setattr(
        task8_fixture, "publish_task8_reporting_fixture", lambda *args, **kwargs: None
    )
    cfg = _cfg(tmp_path)
    publish_task7_reporting_fixture(cfg)
    summary, sources = task7_summary(cfg, (11,))
    assert summary["method_version"] == 2
    assert cfg.seat_behavior_summaries_path(2) in sources
    markdown = "\n".join(task7_markdown(summary))
    for metric in (
        "hot_dice_opportunities_per_turn",
        "actual_hot_dice_continuations_per_turn",
        "automatic_hot_dice_continuations_per_turn",
    ):
        assert metric in markdown


def test_reporting_writes_sidecar_validated_json_markdown_and_plot(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _publish_inputs(cfg)

    run(cfg, execution_scope="single_root")

    report = json.loads(cfg.structure_report_json_path().read_text(encoding="utf-8"))
    markdown = cfg.structure_report_markdown_path().read_text(encoding="utf-8")
    assert report["support"]["player_counts"] == [2]
    assert report["support"]["k_weights"] == {"2": 1.0}
    assert report["report_contract_version"] == 11
    assert report["profile"]["purpose"] == "integration"
    assert report["profile"]["production_eligible"] is False
    assert "release_eligible" not in report["profile"]
    assert report["profile"]["release_status"] == "see_pipeline_health"
    assert "pending_final_audit" not in markdown
    assert "`pipeline_health.json` (`release_audit`)" in markdown
    assert report["conditioning"]["trueskill"] == TRUESKILL_CONDITIONING
    completion = json.loads(
        stage_done_path(cfg.stage_dir("reporting"), "structure_reporting").read_text(
            encoding="utf-8"
        )
    )
    assert completion["state"] == "complete_valid"
    assert len(completion["stage_identity_sha256"]) == 64
    assert completion["outputs"]
    report_identity = load_authenticated_sidecar(cfg.structure_report_json_path())
    assert report_identity.versions.artifact_contract_version == 3
    assert report_identity.versions.method_versions["structure_report_contract_version"] == 11
    assert report["performance"]["primary_rate"] == "win_rate_per_attempt"
    assert report["safety_limits"]["games_attempted"] == 10
    assert report["safety_limits"]["games_completed"] == 10
    assert report["safety_limits"]["games_safety_limit"] == 0
    assert report["h2h"]["role"] == "primary_two_player_finalist_inference"
    assert report["h2h"]["games_attempted"] == 100
    assert report["h2h"]["games_completed"] == 100
    assert report["h2h"]["games_safety_limit"] == 0
    assert report["h2h"]["unique_best_claim_permitted"] is True
    assert report["robustness"]["pareto_members"] == ["1"]
    assert report["behavior_opportunity_parameters"]["overall_opportunity"][0]["weights"] == [1.0]
    assert "within-model interaction" in markdown
    assert "not relative lift" in markdown
    assert "matched_support" in markdown
    assert str(cfg.parameter_response_support_path(2)) in report["artifact_sources"]
    assert "Unique best among the frozen two-player finalists" in markdown
    assert "does not qualify for production use" in markdown
    assert cfg.structure_report_plot_path().stat().st_size > 0
    for path in (
        cfg.structure_report_json_path(),
        cfg.structure_report_markdown_path(),
        cfg.structure_report_plot_path(),
    ):
        validate_artifact_sidecar(path, expected={"scope": "diagnostics"})


def test_fixed_design_stability_report_has_no_inferential_labels() -> None:
    rank = pd.DataFrame(
        {
            "root_a": [11],
            "root_b": [22],
            "spearman_rank_correlation": [0.9],
            "p95_absolute_rank_movement": [2.0],
        }
    )
    inclusion = pd.DataFrame(
        {
            "root_seed": [11, 22],
            "strategy": [1, 1],
            "top_n_size": [1, 1],
            "bootstrap_top_n_inclusion_frequency": [1.0, 0.95],
        }
    )

    summary = _tournament_stability_summary(rank, inclusion)

    assert summary["interpretation"] == (
        "fixed_design_descriptive_reproducibility_with_monte_carlo_precision"
    )
    serialized = json.dumps(summary, sort_keys=True).lower()
    assert "statistically_" not in serialized
    assert "significance" not in serialized
    assert "rejection" not in serialized


def test_report_publishes_joint_conclusions_with_configured_tolerance(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg.head2head.delta_equivalence = 0.017
    _publish_inputs(cfg)
    inference = pq.read_table(cfg.h2h_pairwise_inference_path()).to_pandas()
    for field, value in {
        "d_ab": 0.01,
        "ordinary_d_low": 0.006,
        "ordinary_d_high": 0.014,
        "simultaneous_d_low": 0.004,
        "simultaneous_d_high": 0.016,
        "practical_dominance_a": False,
        "equivalent": True,
        "decision_class": "statistical_only_advantage_a_and_equivalent",
    }.items():
        inference.loc[0, field] = value
    _write_frame(
        cfg,
        cfg.h2h_pairwise_inference_path(),
        inference,
        scope=ArtifactScope.H2H_2P,
        operation="seat_adjusted_score_inference",
    )
    dominance = json.loads(cfg.h2h_dominance_summary_path().read_text())
    dominance.update(unique_best=None, unique_best_claim_permitted=False)
    _write_json(cfg, cfg.h2h_dominance_summary_path(), dominance, "summarize_dominance_claims")
    run(cfg, execution_scope="single_root")
    report = json.loads(cfg.structure_report_json_path().read_text())
    h2h = report["h2h"]
    assert h2h["statistical_advantage_pair_count"] == 1
    assert h2h["equivalent_pair_count"] == 1
    assert h2h["statistical_advantage_and_equivalence_pair_count"] == 1
    assert h2h["practical_dominance_pair_count"] == 0
    assert h2h["unresolved_pair_count"] == 0
    assert h2h["pair_intervals"][0]["equivalent"]
    markdown = cfg.structure_report_markdown_path().read_text()
    assert "+/-1.7 percentage points" in markdown
    assert "conditional on completed games" in markdown
    assert (
        "| 1 / 2 | 100 | 1 | [0.4, 1.6] | statistical_only_advantage_a_and_equivalent |" in markdown
    )


def _claim_report(
    *,
    unresolved: int = 0,
    cycles: int = 0,
    equivalent: int = 0,
    unique: str | None = None,
    permitted: bool = False,
) -> dict[str, Any]:
    return {
        "profile": {
            "purpose": "integration",
            "reduced_resolution": True,
            "production_eligible": False,
            "production_qualification": {"configuration_qualified": False},
            "production_ineligibility_reasons": ["fixture: reduced resolution"],
            "release_status": "see_pipeline_health",
            "configured_resolution": 0.08,
            "workload_by_k": {"2": {"achieved_resolution": 0.04}},
            "bootstrap_replicates": 500,
            "rng_partitions": 8,
            "candidate_contribution_size_by_method": {"win_rate": 8, "trueskill": 8},
            "frozen_candidate_cap": 12,
            "final_h2h": {
                "final_candidate_count": 2,
                "unordered_pair_count": 1,
                "planned_completed_games": 100,
            },
        },
        "robustness": {
            "pareto_member_count": 2,
            "pareto_members": ["A", "B"],
            "maximin_descriptive_leader": "A",
        },
        "h2h": {
            "unresolved_pair_count": unresolved,
            "cycle_group_count": cycles,
            "equivalent_pair_count": equivalent,
            "delta_equivalence": 0.03,
            "unique_best": unique,
            "unique_best_claim_permitted": permitted,
            "operationally_nonviable_candidates": [],
        },
    }


def test_claim_language_snapshots_cover_null_cycle_unresolved_equivalence_and_unique() -> None:
    assert _claim_lines(_claim_report())[-1] == (
        "No unique-best claim is permitted by the direct-dominance rule."
    )
    assert any(
        "cycle groups remain explicit" in line for line in _claim_lines(_claim_report(cycles=1))
    )
    assert any("remain unresolved" in line for line in _claim_lines(_claim_report(unresolved=2)))
    assert any(
        "configured equivalence rule" in line for line in _claim_lines(_claim_report(equivalent=1))
    )
    assert any(
        "Unique best among" in line
        for line in _claim_lines(_claim_report(unique="A", permitted=True))
    )
    assert any(
        "not a unique-best claim" in line
        for line in _claim_lines(_claim_report(unique="A", permitted=False))
    )


def test_markdown_uses_external_diagnostic_label_for_multi_k_claims() -> None:
    report = _claim_report(unique="A", permitted=False)
    report.update(
        {
            "execution_scope": "root_pair",
            "roots": [11, 22],
            "support": {"player_counts": [2, 4], "k_weights": {"2": 0.5, "4": 0.5}},
            "candidate_family": {"controls": []},
            "agreement": {
                "final_contribution_overlap": {},
                "rank_agreement": {},
                "admission_counts": {},
                "selection_conditioned_h2h": {},
            },
        }
    )
    report["h2h"].update(
        {
            "role": "external_two_player_finalist_diagnostic",
            "pair_intervals_artifact": "pairwise_inference.parquet",
        }
    )
    report["claim_language"] = _claim_lines(report)

    markdown = render_markdown(report)

    assert "external_two_player_finalist_diagnostic" in markdown
    assert "not a unique-best claim for the configured multi-k" in markdown
    assert "does not qualify for production use" in markdown
