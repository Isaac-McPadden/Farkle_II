"""A bounded analysis-to-report witness from fixed rows and frozen H2H counts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.helpers.artifact_sidecars import publish_v3_strategy_manifest
from tests.helpers.h2h_oracle import execute_oracle, plan_oracle, write_fixture_contribution
from tests.helpers.rare_event_calibration import interval_reference
from tests.helpers.task7_fixture import publish_task7_parameter_fixture
from tests.helpers.task8_fixture import publish_task8_reporting_fixture
from tests.unit.analysis.test_h2h_inference import _interval_reference as score_interval_reference
from tests.unit.analysis.test_structure_reporting import _cfg, _publish_rng_inputs

from farkle.analysis import curate, ingest, screening, seat_behavior, structure_agreement
from farkle.analysis.all_player_metrics import build_all_player_batch_metrics
from farkle.analysis.candidate_family import freeze_h2h_candidate_family
from farkle.analysis.dominance import build_dominance_outputs
from farkle.analysis.h2h_inference import run_h2h_inference
from farkle.analysis.outcome_precision import build_outcome_precision
from farkle.analysis.outcome_publication import build_outcome_distributions
from farkle.analysis.performance import build_canonical_performance
from farkle.analysis.structure_reporting import run as publish_report
from farkle.config import AppConfig, ArtifactScope, assign_config_sha
from farkle.simulation import runner
from farkle.simulation.strategies import ThresholdStrategy
from farkle.simulation.workload_planner import plan_tournament_workload
from farkle.utils.artifact_contract import sha256_file, sidecar_path
from farkle.utils.authenticated_contract import (
    load_authenticated_sidecar,
    producer_code_identity,
    validate_authenticated_artifact_unbound,
)
from farkle.utils.schema_helpers import raw_simulation_schema_for
from farkle.utils.streaming_loop import run_streaming_shard


def _publish_fixed_tournament(cfg: AppConfig) -> None:
    ids = (1, 2, 10, 11)
    roster = publish_v3_strategy_manifest(
        cfg,
        tuple(ThresholdStrategy(score_threshold=100 * sid, strategy_id=sid) for sid in ids),
        bind_ordered_roster=True,
    )
    workload = cfg.simulation_workload_plan_path(2)
    plan = plan_tournament_workload(
        root_seed=11,
        k=2,
        strategy_count=4,
        resolution_delta=cfg.screening.resolution_delta,
        batch_count=cfg.batching.target_batches,
        min_shuffles_per_batch=cfg.batching.min_shuffles_per_batch,
    )
    assert (plan.required_shuffles, plan.games_per_shuffle, plan.required_games) == (4, 2, 8)
    runner._write_workload_plan_simulation_output(
        cfg, workload, plan, n_players=2, strategy_manifest=roster
    )
    row_dir = cfg.simulation_row_dir(2)
    assert row_dir is not None
    row_dir.mkdir(parents=True)
    for shuffle, winning_seats in enumerate(((1, 1), (1, None), (2, 1), (None, None))):
        rows = []
        for game, (strategies, winner) in enumerate(
            zip(((2, 1), (10, 11)), winning_seats, strict=True)
        ):
            completed = winner is not None
            scores = (600, 900 if winner == 2 else 300)
            rows.append(
                {
                    "root_seed": 11,
                    "k": 2,
                    "shuffle_index": shuffle,
                    "game_index": game,
                    "deterministic_batch_id": shuffle // 2,
                    "shuffle_seed": 100 + shuffle,
                    "game_seed": 200 + 2 * shuffle + game,
                    "rng_scheme_version": 2,
                    "rng_purpose_namespace": 102,
                    "outcome_schema_version": 2,
                    "termination_status": "completed" if completed else "safety_limit",
                    "hit_safety_limit": not completed,
                    "winner_seat": f"P{winner}" if completed else None,
                    "winner_strategy": strategies[winner - 1] if winner is not None else None,
                    "winning_score": max(scores) if completed else None,
                    "victory_margin": 300 if completed else None,
                    "seat_ranks": [f"P{winner}", f"P{3 - winner}"] if winner else [None, None],
                    "n_rounds": 1,
                }
            )
            for seat, (sid, score) in enumerate(zip(strategies, scores, strict=True), 1):
                exposure = {
                    "strategy": sid,
                    "score": score,
                    "highest_turn": score,
                    "rolls": 2,
                    "farkles": 0,
                    "rank": (1 if seat == winner else 2) if completed else None,
                    "loss_margin": (0 if seat == winner else 300) if completed else None,
                    "n_turns": 2,
                    "hit_max_rounds": not completed,
                    "hot_dice_opportunities": 0,
                    "actual_hot_dice_continuations": 0,
                    "automatic_hot_dice_continuations": 0,
                    "smart_five_uses": 0,
                    "n_smart_five_dice": 0,
                    "smart_one_uses": 0,
                    "n_smart_one_dice": 0,
                }
                rows[-1].update({f"P{seat}_{key}": value for key, value in exposure.items()})
        table = pa.Table.from_pylist(rows, schema=raw_simulation_schema_for(2))
        shard = row_dir / f"rows_{shuffle:06d}.parquet"
        run_streaming_shard(
            out_path=str(shard),
            manifest_path=str(row_dir / "manifest.jsonl"),
            schema=table.schema,
            batch_iter=(table,),
            sidecar=runner._simulation_output_sidecar(
                cfg,
                shard,
                n_players=2,
                operation="publish_simulation_row_shard",
                sources=[roster, workload],
            ),
            manifest_extra={
                "path": shard.name,
                "rows": 2,
                "root_seed": 11,
                "n_players": 2,
                "shuffle_index": shuffle,
                "shuffle_seed": 100 + shuffle,
                "deterministic_batch_id": shuffle // 2,
                "rng_scheme_version": 2,
                "outcome_schema_version": 2,
                "tournament_method_version": 3,
            },
        )
    runner.write_simulation_done(
        cfg,
        2,
        num_shuffles=4,
        shuffles_per_batch=2,
        n_strategies=4,
        outputs=[roster, workload, row_dir],
    )


def _fixed_h2h_counts(block, _path, _limit):
    completed = block["n_completed_required"]
    wins = 0 if block["strategy_a"] == 2 else round(0.8 * completed)
    if block["strategy_a"] == 1 and block["order"] == 1:
        wins = completed - wins
    return dict(
        block,
        games_attempted=completed,
        games_completed=completed,
        wins_seat1=wins,
        wins_seat2=completed - wins,
    )


def _rows(path, key):
    return {tuple(row[column] for column in key): row for row in pq.read_table(path).to_pylist()}


def _assert_tournament(cfg):
    rates = _rows(cfg.performance_by_k_path(2), ("strategy",))
    for strategy, wins, completed, order, tied in (
        (1, 1, 3, 3, 3),
        (2, 2, 3, 1, 1),
        (10, 2, 2, 2, 1),
        (11, 0, 2, 4, 4),
    ):
        row = rates[(strategy,)]
        assert (
            row["raw_wins"],
            row["raw_attempted_exposures"],
            row["raw_completed_exposures"],
        ) == (wins, 4, completed)
        assert row["win_rate_per_attempt"] == wins / 4
        assert row["win_rate_given_completion"] == wins / completed
        assert (row["score_order_position"], row["score_tied_rank"]) == (order, tied)
        assert row["attempted_win_interval_status"] == "exact_binomial"
        assert (row["attempted_win_ci_low"], row["attempted_win_ci_high"]) == pytest.approx(
            interval_reference(wins, 4), abs=2e-12
        )
    assert rates[(2,)]["batch_precision_status"] == "diagnostic"
    assert rates[(11,)]["batch_precision_status"] == "degenerate_batches"
    assert rates[(11,)]["batch_interval_high"] is None
    screening_rows = pq.read_table(cfg.screening_path()).to_pylist()
    assert [row["strategy"] for row in screening_rows] == [2, 10, 1, 11]
    assert [row["strategy"] for row in screening_rows if row["observed_top_n"]] == [2]
    support = _rows(cfg.outcome_support_path(2), ("strategy", "seat"))
    assert (support[(11, 2)]["attempted"], support[(11, 2)]["wins"]) == (4, 0)
    assert (support[(11, 1)]["attempted"], support[(11, 1)]["support_status"]) == (
        0,
        "verified_zero",
    )
    outcome_precision = _rows(cfg.outcome_precision_path(2), ("strategy", "seat", "summary_id"))
    assert outcome_precision[(11, 2, "completed_win_rate")]["estimate"] == 0.0
    absent = outcome_precision[(11, 1, "completed_win_rate")]
    assert absent["status"] == "verified_zero"
    assert absent["denominator"] == 0 and absent["estimate"] is None and absent["ci_high"] is None
    joint = load_authenticated_sidecar(cfg.performance_bootstrap_path())
    assert (
        joint.method_contract.uncertainty_method
        == "joint_deterministic_batch_resampling_diagnostic"
    )
    bootstrap = _rows(cfg.performance_bootstrap_path(), ("strategy",))
    # Every resample gives 10 either a lower score or a tie with a smaller ID.
    assert bootstrap[(10,)]["top_n_inclusion_probability"] == 0.0
    assert bootstrap[(11,)]["top_n_inclusion_probability"] == 0.0
    family = _rows(cfg.h2h_candidate_family_path(), ("strategy",))
    assert {sid for (sid,), row in family.items() if row["final_family"]} == {1, 2, 11}
    assert (
        family[(2,)]["final_win_rate_contribution"]
        and not family[(10,)]["final_win_rate_contribution"]
    )
    assert family[(2,)]["win_rate_tied_rank"] == family[(10,)]["win_rate_tied_rank"] == 1
    batch = _rows(cfg.metrics_all_player_batch_path(2), ("strategy", "deterministic_batch_id"))
    row = batch[(2, 0)]
    assert (
        row["turn_return_game_weighted_exact"],
        row["turn_return_round_proxy"],
        row["round_proxy_gap"],
        row["round_proxy_relative_gap"],
    ) == (300, 600, -300, -1)


def _assert_report(cfg):
    report = json.loads(cfg.structure_report_json_path().read_bytes())
    guide = json.loads(cfg.analysis_guide_json_path().read_bytes())
    assert report["performance"]["screening_score_leaders"] == ["2", "10"]
    cell = report["safety_limits"]["by_root_k"][0]
    assert (cell["games_attempted"], cell["games_completed"], cell["games_safety_limit"]) == (
        8,
        5,
        3,
    )
    assert (
        cell["declared_chance_benchmark"],
        cell["completion_game_rate"],
        cell["completion_rate_divided_by_k"],
    ) == (1 / 2, 5 / 8, 5 / 16)
    assert cell["marginal_interval_status_counts"] == {"exact_binomial": 4}
    assert guide["coverage"]["tournament_win_rate_benchmarks"] == [cell]
    products = {row["path"]: row for row in guide["artifact_dictionary"]}
    assert products[str(cfg.outcome_support_path(2))]["status_counts"] == {
        "support_status": {"observed": 8, "verified_zero": 4}
    }
    behavior = {
        (row["conditioning"], row["metric"]): row
        for row in report["behavior_opportunity_parameters"]["root_k_cells"][0]["behavior"]
    }
    assert behavior[("all_attempted", "round_proxy_gap")]["estimate"] == -243.75
    assert behavior[("all_attempted", "round_proxy_relative_gap")]["estimate"] == -1.0
    assert report["h2h"]["equivalent_pair_count"] == 1
    assert report["h2h"]["practical_dominance_pair_count"] == 2
    assert report["h2h"]["statistical_advantage_pair_count"] == 2
    assert report["h2h"]["unresolved_pair_count"] == 0
    dominance = json.loads(cfg.h2h_dominance_summary_path().read_bytes())
    assert dominance["practical_edge_count"] == 2 and dominance["unique_best"] == "1"
    n = report["h2h"]["n_completed_required_per_root_order_block"]
    inference = _rows(cfg.h2h_pairwise_inference_path(), ("strategy_a", "strategy_b"))
    guide_pairs = {
        pair["pair_id"]: pair for pair in guide["coverage"]["h2h"]["supporting_pairwise_detail"]
    }
    for pair in report["h2h"]["pair_intervals"]:
        a, b = int(pair["strategy_a"]), int(pair["strategy_b"])
        x1 = 0 if a == 2 else round(0.8 * n)
        x2 = 0 if a == 2 else n - x1
        expected = inference[(a, b)]
        assert pair["d_ab"] == pytest.approx((x1 - x2) / (2 * n))
        for name, alpha in (("ordinary", 0.02), ("simultaneous", 0.02 / 3)):
            actual = tuple(pair[f"{name}_d_{end}"] for end in ("low", "high"))
            assert actual == tuple(expected[f"{name}_d_{end}"] for end in ("low", "high"))
            assert actual == pytest.approx(
                tuple(x / 2 for x in score_interval_reference(x1, n, x2, n, alpha)), abs=3e-9
            )
        assert pair["equivalent"] is (a == 2)
        assert pair["practical_dominance_a"] is (a == 1)
        guide_pair = guide_pairs[pair["pair_id"]]
        assert guide_pair["decision_class"] == pair["decision_class"]
        assert guide_pair["simultaneous_d_high"] == pair["simultaneous_d_high"]
    markdown = cfg.structure_report_markdown_path().read_text(encoding="utf-8")
    for phrase in (
        "| root_11 | 2 | 8 | 5 | 3 | 50.00% | 62.50% | 31.25% |",
        "in a safety stop records a loss",
        "pointwise 95% exact binomial intervals",
        "descriptive diagnostics",
        "ascending numeric strategy ID",
        "nominal at 2%",
        "zero-advantage null",
        "Original seat order resolves equal losing scores",
        "| Completed behavior | Estimate | Denominator |",
        "| round_proxy_gap | -255.0 | 10 |",
        "| round_proxy_relative_gap | -1.0 | 2550.0 |",
    ):
        assert phrase in markdown


@pytest.mark.integration
def test_phase_c_statistical_pipeline(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg._code_identity = producer_code_identity(AppConfig())
    cfg.sim.row_dir = Path("rows")
    cfg.analysis.n_jobs = cfg.ingest.n_jobs = 1
    cfg.screening.resolution_delta = 0.9
    cfg.batching.target_batches = cfg.batching.min_shuffles_per_batch = 2
    cfg.screening.practical_delta_by_k = {2: 0.03}
    cfg.screening.bootstrap_replicates = 20
    cfg.screening.candidate_contribution_size = 1
    cfg.screening.controls = [11]
    cfg.head2head.practical_delta = 0.10
    cfg.head2head.sensitivity_deltas = (0.10,)
    cfg.head2head.delta_equivalence = 0.03
    assign_config_sha(cfg)
    _publish_fixed_tournament(cfg)
    ingest.run(cfg)
    curate.run(cfg)

    def analyze():
        metrics = build_all_player_batch_metrics(cfg, 2)
        performance = build_canonical_performance(cfg)
        screening.run(cfg)
        outcomes = build_outcome_distributions(cfg, 2)
        outcome_precision = build_outcome_precision(cfg, 2)
        behavior = seat_behavior.build_seat_behavior(cfg, 2)
        opportunity = seat_behavior.build_equal_k_opportunity(cfg)
        return (
            metrics,
            *performance.all_paths,
            cfg.screening_path(),
            *outcomes,
            *outcome_precision,
            *behavior,
            opportunity,
        )

    upstream = analyze()
    write_fixture_contribution(
        cfg,
        cfg.trueskill_candidate_contribution_path(),
        pd.DataFrame(
            {
                "strategy": [1, 2, 10, 11],
                "mean_percentile_rank": [1.0, 0.75, 0.5, 0.25],
                "candidate_contribution_rank": [1, 2, 3, 4],
                "complete_support": [True] * 4,
            }
        ),
        scope=ArtifactScope.ACROSS_K,
        operation="equal_root_k_percentile_mean",
        seed_scope="single_root",
        sources=(cfg.strategy_manifest_root_path(),),
    )
    _publish_rng_inputs(cfg)
    publish_task7_parameter_fixture(cfg)
    publish_task8_reporting_fixture(cfg, include_authorization=False)

    def downstream():
        family = freeze_h2h_candidate_family(cfg)
        plan_oracle(cfg)
        execution = execute_oracle(cfg, block_runner=_fixed_h2h_counts, n_jobs=1)
        inference = run_h2h_inference(cfg)
        dominance = build_dominance_outputs(cfg)
        structure_agreement.run(cfg, execution_scope="single_root")
        publish_report(cfg, execution_scope="single_root")
        return (
            *family.all_paths,
            cfg.h2h_power_plan_path(),
            cfg.h2h_block_manifest_path(),
            cfg.h2h_cap_authorization_path(),
            execution.execution_state,
            execution.order_counts,
            *execution.block_paths,
            *inference.all_paths,
            *dominance.all_paths,
            cfg.structure_agreement_summary_path(),
            cfg.structure_report_json_path(),
            cfg.structure_report_markdown_path(),
            cfg.structure_report_plot_path(),
            cfg.analysis_guide_json_path(),
            cfg.analysis_guide_markdown_path(),
        )

    downstream_paths = downstream()
    _assert_tournament(cfg)
    _assert_report(cfg)
    expected_versions = {
        cfg.metrics_all_player_batch_path(2): ("all_player_batch_method_version", 3),
        cfg.h2h_pairwise_inference_path(): ("h2h_score_interval_method_version", 2),
        cfg.structure_report_json_path(): ("behavior_report_method_version", 3),
    }
    for path, (key, value) in expected_versions.items():
        assert load_authenticated_sidecar(path).versions.method_versions[key] == value
    marginal = load_authenticated_sidecar(cfg.performance_by_k_path(2)).method_contract
    assert marginal.uncertainty_method == "pointwise_exact_binomial_and_batch_diagnostic_v1"
    assert marginal.ordinary_alpha == 0.05
    paths = (*upstream, *downstream_paths)
    for path in paths:
        seal = validate_authenticated_artifact_unbound(path, validate_provenance=False)
        assert seal.stage_identity.code == cfg._code_identity
        assert "publication_science_v1" in seal.stage_identity.immutable_design_identities
    files = tuple(file for path in paths for file in (path, sidecar_path(path)))
    before = [(sha256_file(file), file.stat().st_mtime_ns) for file in files]
    assert analyze() == upstream
    assert downstream() == downstream_paths
    assert [(sha256_file(file), file.stat().st_mtime_ns) for file in files] == before
