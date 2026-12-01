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
from farkle.utils.artifacts import write_parquet_artifact_atomic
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
def _publish_inputs(cfg: AppConfig, *, joint_conclusions: bool = False) -> None:
    """Publish a real frozen plan and authorization over synthetic counts."""
    from tests.helpers.artifact_sidecars import publish_v3_strategy_manifest
    from tests.helpers.h2h_oracle import execute_oracle, plan_oracle, write_fixture_contribution
    from tests.helpers.task7_fixture import publish_task7_reporting_fixture

    from farkle.analysis.all_player_metrics import ATTEMPT_CONDITIONING
    from farkle.analysis.candidate_family import freeze_h2h_candidate_family
    from farkle.analysis.dominance import build_dominance_outputs
    from farkle.analysis.h2h_inference import run_h2h_inference
    from farkle.analysis.structure_agreement import run as run_agreement
    from farkle.simulation.strategies import ThresholdStrategy

    cfg.screening.candidate_contribution_size = 2
    _publish_rng_inputs(cfg)
    publish_v3_strategy_manifest(
        cfg, tuple(ThresholdStrategy(score_threshold=100 * sid, strategy_id=sid) for sid in (1, 2))
    )
    by_k = pd.DataFrame(
        {
            "root_seed": [11, 11],
            "strategy": pd.array([1, 2], dtype="Int32"),
            "chance_delta": [-0.2, 0.0],
            "raw_wins": [3, 5],
            "raw_attempted_exposures": [10, 10],
            "raw_completed_exposures": [8, 8],
            "raw_safety_limit_exposures": [2, 2],
            "safety_limit_exposure_rate": [0.2, 0.2],
            "win_rate_per_attempt": [3 / 10, 5 / 10],
            "win_rate_given_completion": [3 / 8, 5 / 8],
            "attempted_win_interval_status": ["model_unverified"] * 2,
            "attempted_win_ci_low": [float("nan")] * 2,
            "attempted_win_ci_high": [float("nan")] * 2,
            "batch_precision_status": ["insufficient_batches"] * 2,
            "score_order_position": [2, 1],
            "score_tied_rank": [2, 1],
        }
    )
    by_k_path = cfg.performance_by_k_path(2)
    _write_frame(
        cfg,
        by_k_path,
        by_k,
        scope=ArtifactScope.BY_K,
        operation="aggregate_performance_by_strategy",
        conditioning=ATTEMPT_CONDITIONING,
    )
    across = by_k[
        [
            "strategy",
            "raw_attempted_exposures",
            "raw_completed_exposures",
            "raw_safety_limit_exposures",
            "safety_limit_exposure_rate",
            "score_order_position",
            "score_tied_rank",
        ]
    ].assign(complete_support=True, equal_k_score=by_k["chance_delta"])
    _write_frame(
        cfg,
        cfg.performance_across_k_path(),
        across,
        scope=ArtifactScope.ACROSS_K,
        operation="equal_k_mean",
        k_aggregation_method="equal_k",
        conditioning=ATTEMPT_CONDITIONING,
        sources=(by_k_path,),
    )
    write_fixture_contribution(
        cfg,
        cfg.trueskill_candidate_contribution_path(),
        pd.DataFrame(
            {
                "strategy": [1, 2],
                "mean_percentile_rank": [1.0, 0.5],
                "candidate_contribution_rank": [1, 2],
                "complete_support": [True, True],
            }
        ),
        scope=ArtifactScope.ACROSS_K,
        operation="equal_root_k_percentile_mean",
        seed_scope="single_root",
    )
    publish_task7_reporting_fixture(cfg, include_authorization=False)
    freeze_h2h_candidate_family(cfg)
    plan_oracle(cfg)

    def fixed_counts(block: dict[str, Any], _path: Path, _limit: int) -> dict[str, Any]:
        completed = int(block["n_completed_required"])
        if joint_conclusions:
            seat1 = max(8, round(0.01 * completed)) if block["order"] == 0 else 0
        else:
            a_wins = round(0.75 * completed)
            seat1 = a_wins if block["order"] == 0 else completed - a_wins
        return {
            **block,
            "games_attempted": completed,
            "games_completed": completed,
            "wins_seat1": seat1,
            "wins_seat2": completed - seat1,
        }

    execute_oracle(cfg, block_runner=fixed_counts, n_jobs=1)
    run_h2h_inference(cfg)
    build_dominance_outputs(cfg)
    run_agreement(cfg, execution_scope="single_root")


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
    assert summary["method_version"] == 3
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
    assert report_identity.versions.method_versions["behavior_report_method_version"] == 3
    assert report["statistical_interpretation_version"] == 1
    assert report["performance"]["primary_rate"] == "win_rate_per_attempt"
    assert report["safety_limits"]["games_attempted"] == 10
    assert report["safety_limits"]["games_completed"] == 8
    assert report["safety_limits"]["games_safety_limit"] == 2
    assert report["h2h"]["role"] == "primary_two_player_finalist_inference"
    from farkle.analysis.h2h_authorization import (
        validate_authorization,
        validate_authorization_sources,
    )
    from farkle.utils.frozen_h2h import SYNTHETIC_ENGINE, frozen_family_inputs

    plan = json.loads(cfg.h2h_power_plan_path().read_text(encoding="utf-8"))
    authorization = json.loads(cfg.h2h_cap_authorization_path().read_text(encoding="utf-8"))
    assert plan["frozen_design"]["engine"] == SYNTHETIC_ENGINE
    assert cfg.h2h_block_manifest_path() in frozen_family_inputs(cfg)
    validate_authorization(authorization, plan, require_ready=True)
    validate_authorization_sources(
        authorization, cfg.h2h_power_plan_path(), cfg.h2h_block_manifest_path()
    )
    assert report["h2h"]["games_attempted"] == plan["total_completed_required"]
    assert report["h2h"]["games_completed"] == plan["total_completed_required"]
    assert report["h2h"]["games_safety_limit"] == 0
    assert report["h2h"]["unique_best_claim_permitted"] is True
    assert report["robustness"]["pareto_members"] == ["2"]
    assert report["performance"]["screening_score_leaders"] == ["2"]
    assert str(report["h2h"]["unique_best"]) == "1"
    benchmark = report["safety_limits"]["by_root_k"][0]
    assert benchmark["declared_chance_benchmark"] == 0.5
    assert benchmark["completion_game_rate"] == 0.8
    assert benchmark["completion_rate_divided_by_k"] == 0.4
    assert benchmark["marginal_interval_status_counts"] == {"model_unverified": 2}
    assert benchmark["batch_precision_status_counts"] == {"insufficient_batches": 2}
    by_k = pq.read_table(benchmark["strategy_rate_artifact"]).to_pylist()
    assert by_k[0]["win_rate_per_attempt"] == 3 / 10
    assert by_k[0][report["performance"]["completed_only_rate"]] == 3 / 8
    assert "| root_11 | 2 | 10 | 8 | 2 | 50.00% | 80.00% | 40.00% |" in markdown
    assert "nominal at 2%" in markdown
    assert "zero-advantage null" in markdown
    assert "Original seat order resolves equal losing scores" in markdown
    assert "sigma is uncertainty in the model state" in markdown
    assert "softmax(mu / beta)" in markdown
    assert "ascending numeric strategy ID" in markdown
    assert "Unavailable precision" in markdown
    assert "Historical opportunity and actual-continuation counts are unavailable" in markdown
    assert "| round_proxy_gap | -300.0 | 2 |" in markdown
    assert "| round_proxy_relative_gap | -1.0 | 600.0 |" in markdown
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
    _publish_inputs(cfg, joint_conclusions=True)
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
    published = pq.read_table(cfg.h2h_pairwise_inference_path()).to_pylist()[0]
    pair = h2h["pair_intervals"][0]
    assert pair["d_ab"] == published["d_ab"]
    assert 0 < pair["simultaneous_d_low"] < pair["simultaneous_d_high"] < 0.017
    assert pair["simultaneous_d_high"] == published["simultaneous_d_high"]
    assert "statistical_only_advantage_a_and_equivalent |" in markdown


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
