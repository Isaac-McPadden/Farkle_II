from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.stats import norm
from tests.helpers.h2h_oracle import execute_oracle, plan_oracle, publish_fixture_family

from farkle.analysis import h2h_schedule as h2h_schedule_module
from farkle.analysis.h2h_schedule import (
    DEFAULT_H2H_CHECKPOINT_ATTEMPT_LIMIT,
    SCORE_TEST_ID,
    execute_h2h_schedule,
    implemented_score_test_power,
    independent_score_planning_power,
    plan_h2h_chunk,
    plan_h2h_schedule,
)
from farkle.config import AppConfig, IOConfig, SimConfig
from farkle.utils import authenticated_contract, release_identity
from farkle.utils.artifact_contract import (
    sidecar_path,
    validate_artifact_sidecar,
)
from farkle.utils.random import RandomPurpose, coordinate_seed
from farkle.utils.stage_completion import CompletionState
from farkle.utils.telemetry import SupervisorHeartbeatRecorder, use_supervisor_recorder


def _cfg(tmp_path: Path, *, roots: tuple[int, ...] = (11, 22)) -> AppConfig:
    sim = SimConfig(
        seed=roots[0],
        seed_list=list(roots),
        n_players_list=[2, 4],
    )
    cfg = AppConfig(
        io=IOConfig(results_dir_prefix=tmp_path / "results"),
        sim=sim,
    )
    from tests.helpers.artifact_sidecars import clean_test_code_identity

    cfg._code_identity = clean_test_code_identity()
    cfg.screening.practical_delta_by_k = {2: 0.03, 4: 0.03}
    cfg.screening.delta_across_k = 0.03
    cfg.head2head.total_game_cap = None
    cfg.head2head.n_jobs = 1
    return cfg


def _write_frozen_family(cfg: AppConfig, strategies: tuple[int, ...] = (1, 2, 3)) -> None:
    from tests.helpers.artifact_sidecars import publish_v3_strategy_manifest

    from farkle.simulation.strategies import ThresholdStrategy

    publish_v3_strategy_manifest(
        cfg, tuple(ThresholdStrategy(strategy_id=sid) for sid in strategies)
    )
    publish_fixture_family(cfg, list(strategies))


def _recount_terminal_pairs(schedule: list[dict[str, Any]], committed: dict[str, str]) -> int:
    pairs = {row["pair_id"] for row in schedule}
    return sum(
        all(
            committed.get(str(row["block_id"])) in {"complete", "unresolved_nonviable"}
            for row in schedule
            if row["pair_id"] == pair
        )
        for pair in pairs
    )


def test_completed_pair_accounting_is_idempotent_for_out_of_order_terminal_blocks() -> None:
    schedule = [
        {"pair_id": pair, "block_id": f"{pair}/{index}"}
        for pair, size in enumerate((2, 3, 1))
        for index in range(size)
    ]
    progress = h2h_schedule_module._CompletedPairProgress({0: 2, 1: 3, 2: 1})
    committed: dict[str, str] = {}
    assert progress.completed_pairs == 0
    for index in (4, 5, 4, 1, 2, 3, 1, 0, 5):
        block = schedule[index]
        committed[str(block["block_id"])] = "unresolved_nonviable" if index == 4 else "complete"
        progress.record_terminal(block)
        assert progress.completed_pairs == _recount_terminal_pairs(schedule, committed)
    assert progress.completed_pairs == 3


@pytest.mark.parametrize(
    ("progress", "limit", "expected_start", "expected_stop", "expected_cap"),
    [
        ({"n_completed_required": 1_974, "max_attempts": 3_948}, 5_000, 0, 3_948, True),
        (
            {
                "n_completed_required": 1_974,
                "max_attempts": 3_948,
                "games_attempted": 1_000,
                "games_completed": 990,
            },
            5_000,
            1_000,
            3_948,
            True,
        ),
        ({"n_completed_required": 20, "max_attempts": 40}, 5_000, 0, 40, True),
        ({"n_completed_required": 6_000, "max_attempts": 12_000}, 5_000, 0, 5_000, False),
        (
            {
                "n_completed_required": 6_000,
                "max_attempts": 12_000,
                "games_attempted": 11_950,
                "games_completed": 5_950,
            },
            5_000,
            11_950,
            12_000,
            True,
        ),
    ],
)
def test_h2h_chunk_planning_is_deterministic_and_cap_bounded(
    progress: dict[str, int],
    limit: int,
    expected_start: int,
    expected_stop: int,
    expected_cap: bool,
) -> None:
    first = plan_h2h_chunk(progress, max_attempts_per_checkpoint=limit)
    second = plan_h2h_chunk(dict(progress), max_attempts_per_checkpoint=limit)

    assert first == second
    assert first.attempt_index_start == expected_start
    assert first.attempt_index_stop_exclusive == expected_stop
    assert first.attempt_count == expected_stop - expected_start
    assert first.reaches_attempt_cap is expected_cap


def test_default_h2h_chunk_bound_covers_frozen_production_planning_range() -> None:
    plan = plan_h2h_chunk(
        {"n_completed_required": 2_191, "max_attempts": 4_382},
    )

    assert DEFAULT_H2H_CHECKPOINT_ATTEMPT_LIMIT == 5_000
    assert plan.attempt_count == 4_382
    assert plan.reaches_attempt_cap is True


def test_large_chunk_plan_boundaries_cover_exact_attempt_prefix() -> None:
    block: dict[str, int] = {
        "n_completed_required": 6_000,
        "max_attempts": 12_000,
        "games_attempted": 0,
        "games_completed": 0,
    }
    boundaries = [0]
    while block["games_attempted"] < block["max_attempts"]:
        chunk = plan_h2h_chunk(block, max_attempts_per_checkpoint=5_000)
        assert chunk.attempt_index_start == boundaries[-1]
        block["games_attempted"] = chunk.attempt_index_stop_exclusive
        boundaries.append(chunk.attempt_index_stop_exclusive)

    assert boundaries == [0, 5_000, 10_000, 12_000]
    assert (
        sum(stop - start for start, stop in zip(boundaries, boundaries[1:], strict=False)) == 12_000
    )


def test_block_progress_column_order_is_independent_of_checkpoint_history() -> None:
    block: dict[str, Any] = {
        "family_hash": "a" * 64,
        "schedule_hash": "b" * 64,
        "block_id": "block",
        "pair_id": 0,
        "root_seed": 11,
        "root_index": 0,
        "order": 0,
        "n_completed_required": 12,
        "max_attempts": 24,
        "rng_scheme_version": 2,
        "rng_purpose_namespace": int(RandomPurpose.H2H_GAME),
    }
    fresh = h2h_schedule_module._block_progress(
        block,
        games_attempted=12,
        games_completed=12,
        games_safety_limit=0,
        wins_seat1=7,
        wins_seat2=5,
    )
    partial = h2h_schedule_module._block_progress(
        block,
        games_attempted=8,
        games_completed=8,
        games_safety_limit=0,
        wins_seat1=5,
        wins_seat2=3,
    )
    resumed = h2h_schedule_module._block_progress(
        partial,
        games_attempted=12,
        games_completed=12,
        games_safety_limit=0,
        wins_seat1=7,
        wins_seat2=5,
    )

    assert list(fresh) == list(resumed)
    assert fresh == resumed
    assert list(fresh).index("wins_b") < list(fresh).index("games_attempted")


def test_score_power_is_monotone_in_games_and_effect() -> None:
    alpha = 0.02 / 10

    low_games = independent_score_planning_power(1_000, 0.56, 0.50, alpha)
    high_games = independent_score_planning_power(2_000, 0.56, 0.50, alpha)
    larger_effect = independent_score_planning_power(1_000, 0.58, 0.48, alpha)

    assert high_games > low_games
    assert larger_effect > low_games


def test_implemented_score_power_matches_brute_force_small_case() -> None:
    nobs = 5
    q_ab = 0.68
    q_ba = 0.34
    alpha = 0.12
    expected = 0.0
    for count1 in range(nobs + 1):
        probability1 = math.comb(nobs, count1) * q_ab**count1 * (1.0 - q_ab) ** (nobs - count1)
        for count2 in range(nobs + 1):
            probability2 = math.comb(nobs, count2) * q_ba**count2 * (1.0 - q_ba) ** (nobs - count2)
            common = (count1 + count2) / (2.0 * nobs)
            variance = common * (1.0 - common) * (2.0 / nobs)
            difference = (count1 - count2) / nobs
            if variance > 0.0:
                p_value = 2.0 * norm.sf(abs(difference / math.sqrt(variance)))
            else:
                p_value = 0.0 if difference else 1.0
            if p_value < alpha:
                expected += probability1 * probability2

    observed = implemented_score_test_power(nobs, q_ab, q_ba, alpha)

    assert observed == pytest.approx(expected, rel=1e-12, abs=1e-14)


def test_exact_power_allocation_handles_review_nonmonotone_small_n_counterexample() -> None:
    observed = h2h_schedule_module._minimum_block_games(
        root_count=1,
        effect=0.10,
        scenarios=(0.0, 0.03, 0.06),
        alpha_per_pair=0.20,
        target_power=0.40,
    )

    assert observed == 1
    assert h2h_schedule_module._worst_scenario_power(
        games_per_root_order_block=1,
        root_count=1,
        effect=0.10,
        scenarios=(0.0, 0.03, 0.06),
        alpha_per_pair=0.20,
    ) == pytest.approx(0.5128)


@pytest.mark.parametrize(
    ("root_count", "effect", "alpha", "target"),
    [
        (1, 0.10, 0.20, 0.30),
        (1, 0.10, 0.20, 0.50),
        (2, 0.08, 0.10, 0.50),
        (2, 0.10, 0.05, 0.60),
    ],
)
def test_exact_power_allocation_matches_brute_force_first_crossing_on_small_domains(
    root_count: int,
    effect: float,
    alpha: float,
    target: float,
) -> None:
    scenarios = (0.0, 0.03, 0.06)
    brute_force = next(
        block
        for block in range(1, 101)
        if min(
            implemented_score_test_power(
                block * root_count,
                0.5 + seat_advantage + effect,
                0.5 + seat_advantage - effect,
                alpha,
            )
            for seat_advantage in scenarios
        )
        >= target
    )

    assert (
        h2h_schedule_module._minimum_block_games(
            root_count=root_count,
            effect=effect,
            scenarios=scenarios,
            alpha_per_pair=alpha,
            target_power=target,
        )
        == brute_force
    )


def test_identical_strategy_family_error_respects_bonferroni_bound() -> None:
    comparisons = 6
    family_alpha = 0.02
    single_comparison_error = implemented_score_test_power(
        40,
        0.5,
        0.5,
        family_alpha / comparisons,
    )

    assert comparisons * single_comparison_error <= family_alpha


def test_power_plan_and_two_root_block_allocation(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _write_frozen_family(cfg)

    artifacts = plan_h2h_schedule(cfg)

    assert artifacts.planning_state is CompletionState.COMPLETE_VALID
    assert artifacts.execution_blocked is False
    assert artifacts.block_manifest is not None
    plan = json.loads(artifacts.power_plan.read_text(encoding="utf-8"))
    assert plan["score_test_id"] == SCORE_TEST_ID
    assert len(plan["schedule_hash"]) == 64
    assert "execution_authorization" not in plan
    assert "total_game_cap" not in plan
    assert "execution_state" not in plan
    assert "completed_block_count" not in plan
    assert plan["alpha_per_pair"] == pytest.approx(0.02 / 3)
    assert plan["n_completed_required_per_pair"] % 4 == 0
    assert plan["max_attempt_multiplier"] == 2.0
    assert plan["min_candidate_completion_rate"] == 0.99
    assert plan["max_attempts_per_root_order_block"] == math.ceil(
        2.0 * plan["n_completed_required_per_root_order_block"]
    )
    assert plan["worst_scenario_achieved_power"] >= 0.80
    assert plan["previous_equal_block_size_worst_power"] < 0.80
    assert plan["profile"]["final_h2h"] == {
        "final_candidate_count": 3,
        "unordered_pair_count": 3,
        "planned_completed_games": plan["total_completed_required"],
        "n_completed_required_per_root_order_block": plan[
            "n_completed_required_per_root_order_block"
        ],
    }
    target_rows = [
        row for row in plan["power_validation"] if row["reported_effect"] == pytest.approx(0.03)
    ]
    assert len(target_rows) == 3
    assert min(row["achieved_power"] for row in target_rows) >= 0.80
    assert {row["power_conditioning"] for row in target_rows} == {
        "exact_completed_games_per_order_achieved"
    }
    authorization = json.loads(cfg.h2h_execution_state_path().read_text(encoding="utf-8"))
    assert authorization["execution_authorization"] == "ready"
    assert authorization["execution_state"] == CompletionState.NOT_STARTED.value

    schedule = pq.read_table(artifacts.block_manifest).to_pandas()
    assert len(schedule) == 3 * 2 * 2
    assert set(schedule["root_seed"]) == {11, 22}
    assert set(schedule["order"]) == {0, 1}
    assert schedule.groupby("pair_id")["n_completed_required"].nunique().eq(1).all()
    assert schedule["block_id"].is_unique
    assert set(schedule["schedule_hash"]) == {plan["schedule_hash"]}
    first_pair = schedule.loc[schedule["pair_id"].eq(0)]
    assert len(first_pair) == 4
    assert first_pair["n_completed_required"].sum() == plan["n_completed_required_per_pair"]

    first = schedule.sort_values(["root_seed", "order"]).iloc[0]
    order_seed = coordinate_seed(
        RandomPurpose.H2H_GAME,
        root_seed=int(first["root_seed"]),
        k=2,
        pair_index=int(first["pair_id"]),
        order=int(first["order"]),
        game_index=0,
    )
    other = schedule.loc[
        (schedule["pair_id"] == first["pair_id"])
        & ((schedule["root_seed"] != first["root_seed"]) | (schedule["order"] != first["order"]))
    ].iloc[0]
    other_seed = coordinate_seed(
        RandomPurpose.H2H_GAME,
        root_seed=int(other["root_seed"]),
        k=2,
        pair_index=int(other["pair_id"]),
        order=int(other["order"]),
        game_index=0,
    )
    assert order_seed != other_seed

    original = pq.read_table(artifacts.block_manifest).to_pandas()
    plan_h2h_schedule(cfg, force=True)
    replay = pq.read_table(artifacts.block_manifest).to_pandas()
    pd.testing.assert_frame_equal(original, replay)


def test_power_plan_stops_before_schedule_when_cap_is_too_small(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg.head2head.total_game_cap = 1
    _write_frozen_family(cfg)

    artifacts = plan_h2h_schedule(cfg)
    plan = json.loads(artifacts.power_plan.read_text(encoding="utf-8"))
    blocked_schedule_hash = plan["schedule_hash"]
    immutable_plan_bytes = artifacts.power_plan.read_bytes()
    immutable_plan_sha256 = hashlib.sha256(immutable_plan_bytes).hexdigest()
    immutable_sidecar_bytes = sidecar_path(artifacts.power_plan).read_bytes()

    assert artifacts.planning_state is CompletionState.COMPLETE_VALID
    assert artifacts.execution_blocked is True
    assert artifacts.block_manifest == cfg.h2h_block_manifest_path()
    assert cfg.h2h_block_manifest_path().exists()
    assert plan["maximum_total_attempts"] > 1
    assert "execution_authorization" not in plan
    assert "total_game_cap" not in plan
    blocked_state = json.loads(cfg.h2h_execution_state_path().read_text(encoding="utf-8"))
    assert blocked_state["execution_authorization"] == "blocked_by_cap"
    assert blocked_state["execution_state"] == CompletionState.BLOCKED_BY_CAP.value
    assert blocked_state["authorized_total_game_cap"] == 1

    cfg.head2head.total_game_cap = plan["maximum_total_attempts"]
    resumed = plan_h2h_schedule(cfg)
    assert resumed.planning_state is CompletionState.COMPLETE_VALID
    assert resumed.execution_blocked is False
    assert resumed.block_manifest is not None
    resumed_plan = json.loads(resumed.power_plan.read_text(encoding="utf-8"))
    assert resumed_plan["schedule_hash"] == blocked_schedule_hash
    assert resumed.power_plan.read_bytes() == immutable_plan_bytes
    assert hashlib.sha256(resumed.power_plan.read_bytes()).hexdigest() == immutable_plan_sha256
    assert sidecar_path(resumed.power_plan).read_bytes() == immutable_sidecar_bytes
    resumed_state = json.loads(cfg.h2h_execution_state_path().read_text(encoding="utf-8"))
    assert resumed_state["execution_authorization"] == "ready"
    assert resumed_state["execution_state"] == CompletionState.NOT_STARTED.value
    assert resumed_state["authorized_total_game_cap"] == plan["maximum_total_attempts"]


def test_single_root_plan_is_explicit_and_even_by_order(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, roots=(11,))
    _write_frozen_family(cfg)

    artifacts = plan_h2h_schedule(cfg)
    plan = json.loads(artifacts.power_plan.read_text(encoding="utf-8"))
    block_manifest = artifacts.block_manifest
    assert block_manifest is not None
    schedule = pq.read_table(block_manifest).to_pandas()

    assert plan["single_root_execution"] is True
    assert plan["n_completed_required_per_pair"] % 2 == 0
    assert len(schedule) == 3 * 2
    assert set(schedule["root_seed"]) == {11}
    validate_artifact_sidecar(
        block_manifest,
        expected={"scope": "h2h_2p", "seed_scope": "single_root"},
    )


def test_single_root_plan_respects_explicit_disable(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, roots=(11,))
    cfg.head2head.allow_single_root = False
    _write_frozen_family(cfg)

    with pytest.raises(ValueError, match="single-root H2H is disabled"):
        plan_h2h_schedule(cfg)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("sensitivity_deltas", (0.03,), "sensitivity_deltas"),
        ("sensitivity_deltas", (0.03, 0.04, 0.04), "sensitivity_deltas"),
    ],
)
def test_statistical_contract_locks_h2h_planning_scenarios(
    tmp_path: Path,
    field: str,
    value: tuple[float, ...],
    message: str,
) -> None:
    cfg = _cfg(tmp_path)
    setattr(cfg.head2head, field, value)

    with pytest.raises(ValueError, match=message):
        cfg.validate_statistical_contract(require_two_roots=True)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("max_attempt_multiplier", 0.99, "max_attempt_multiplier"),
        ("max_attempt_multiplier", math.inf, "max_attempt_multiplier"),
        ("min_candidate_completion_rate", -0.01, "min_candidate_completion_rate"),
        ("min_candidate_completion_rate", 1.01, "min_candidate_completion_rate"),
    ],
)
def test_statistical_contract_validates_h2h_noncompletion_policy(
    tmp_path: Path,
    field: str,
    value: float,
    message: str,
) -> None:
    cfg = _cfg(tmp_path)
    setattr(cfg.head2head, field, value)

    with pytest.raises(ValueError, match=message):
        cfg.validate_statistical_contract(require_two_roots=True)


def test_block_checkpoints_resume_without_regenerating_completed_work(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _write_frozen_family(cfg, strategies=(1, 2))
    plan_oracle(cfg)
    calls: list[str] = []
    completed_counts_seen_by_runner: list[int] = []
    immutable_plan = cfg.h2h_power_plan_path().read_bytes()

    def fake_runner(block: dict[str, Any], _manifest: Path, _chunk: int) -> dict[str, Any]:
        calls.append(str(block["block_id"]))
        state = json.loads(cfg.h2h_execution_state_path().read_text(encoding="utf-8"))
        completed_counts_seen_by_runner.append(int(state["completed_block_count"]))
        games = int(block["n_completed_required"])
        return {
            **block,
            "games_completed": games,
            "wins_seat1": games // 2,
            "wins_seat2": games - games // 2,
        }

    completed = execute_oracle(cfg, n_jobs=1, block_runner=fake_runner)

    assert len(calls) == 4
    assert completed_counts_seen_by_runner == [0, 1, 2, 3]
    counts = pq.read_table(completed.order_counts).to_pandas()
    assert len(counts) == 4
    assert (counts["games_completed"] == counts["n_completed_required"]).all()
    assert (counts["games_attempted"] == counts["games_completed"]).all()
    assert counts["games_safety_limit"].eq(0).all()
    assert counts["replacement_attempt_count"].eq(0).all()
    assert counts["completion_status"].eq("complete").all()
    assert all(path.exists() for path in completed.block_paths)
    state_payload = json.loads(cfg.h2h_execution_state_path().read_text(encoding="utf-8"))
    assert state_payload["execution_state"] == CompletionState.COMPLETE_VALID.value
    assert state_payload["completed_block_count"] == state_payload["total_block_count"] == 4
    assert cfg.h2h_power_plan_path().read_bytes() == immutable_plan
    resumed_plan = plan_oracle(cfg)
    assert resumed_plan.execution_blocked is False

    def fail_if_called(
        _block: dict[str, Any], _manifest: Path, _chunk: int
    ) -> dict[str, Any]:  # pragma: no cover - completed blocks must skip
        raise AssertionError("completed immutable block was regenerated")

    replay = execute_oracle(cfg, n_jobs=1, block_runner=fail_if_called)
    pd.testing.assert_frame_equal(
        pq.read_table(completed.order_counts).to_pandas(),
        pq.read_table(replay.order_counts).to_pandas(),
    )


def test_pair_progress_recounts_authenticated_resume_and_terminal_shortfall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path)
    cfg.head2head.family_alpha = 0.5
    cfg.head2head.target_power = 0.1
    cfg.head2head.practical_delta = 0.2
    _write_frozen_family(cfg)
    plan_oracle(cfg)
    schedule_path = cfg.h2h_block_manifest_path()
    schedule = pq.read_table(schedule_path).to_pylist()
    frozen = schedule_path.read_bytes(), cfg.h2h_power_plan_path().read_bytes()
    committed: dict[str, str] = {}
    counts: list[int] = []
    retry_block: str | None = None
    fail_publication = True
    written = h2h_schedule_module._write_block

    def publish(current_cfg, row, **kwargs):
        nonlocal retry_block
        status = str(row["completion_status"])
        block = str(row["block_id"])
        if fail_publication and row["pair_id"] == 1 and status == "complete":
            retry_block = block
            raise RuntimeError("interrupted before sealing terminal block")
        path = written(current_cfg, row, **kwargs)
        committed[block] = status
        return path

    def run_block(block, _manifest, _chunk):
        pair = int(block["pair_id"])
        attempted = int(block.get("games_attempted", 0))
        target = int(block["n_completed_required"])
        if pair == 0 and block["root_index"] == block["order"] == 0:
            cap = int(block["max_attempts"])
            return {
                **block,
                "games_attempted": cap,
                "games_safety_limit": cap,
                "games_completed": 0,
                "wins_seat1": 0,
                "wins_seat2": 0,
                "completion_status": "unresolved_nonviable",
            }
        if fail_publication and pair == 1 and attempted == 0:
            return {
                **block,
                "games_attempted": 1,
                "games_safety_limit": 1,
                "games_completed": 0,
                "wins_seat1": 0,
                "wins_seat2": 0,
                "completion_status": CompletionState.PARTIAL_RESUMABLE.value,
            }
        if not fail_publication:
            assert pair != 0
            assert attempted == int(block["block_id"] == retry_block)
        return {
            **block,
            "games_attempted": attempted + target,
            "games_safety_limit": attempted,
            "games_completed": target,
            "wins_seat1": target,
            "wins_seat2": 0,
            "completion_status": "complete",
        }

    recorder = SupervisorHeartbeatRecorder(
        logging.getLogger("tests.h2h.recount"), run="pair", autostart=False
    )
    scope = recorder.begin_scope("h2h", run="pair", stage="h2h_execute", phase="action")
    original_update = recorder.update_scope

    def check_update(*args, **kwargs):
        progress = kwargs.get("progress")
        if kwargs.get("phase") == "h2h_execution" and progress is not None:
            count = _recount_terminal_pairs(schedule, committed)
            assert progress["completed_pairs"] == count
            counts.append(count)
        return original_update(*args, **kwargs)

    monkeypatch.setattr(h2h_schedule_module, "_write_block", publish)
    monkeypatch.setattr(recorder, "update_scope", check_update)
    with use_supervisor_recorder(recorder, scope):
        with pytest.raises(RuntimeError, match="interrupted before sealing"):
            execute_oracle(cfg, n_jobs=1, block_runner=run_block)
        assert counts[0] == 0 and counts[-1] == 1
        assert retry_block is not None
        assert committed[retry_block] == CompletionState.PARTIAL_RESUMABLE.value
        counts.clear()
        fail_publication = False
        result = execute_oracle(cfg, n_jobs=1, block_runner=run_block)

    assert counts[0] == 1 and counts[-1] == 3
    assert sorted(set(counts)) == [1, 2, 3]
    assert len(result.block_paths) == len(schedule)
    assert (schedule_path.read_bytes(), cfg.h2h_power_plan_path().read_bytes()) == frozen
    scope.finish(status="success")
    recorder.close()


def test_shared_schedule_authentication_at_checkpoint_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path)
    _write_frozen_family(cfg, strategies=(1, 2))
    schedule = plan_oracle(cfg).block_manifest
    block = pq.read_table(schedule).to_pylist()[0]
    result = h2h_schedule_module._block_progress(
        block,
        games_attempted=1,
        games_completed=1,
        games_safety_limit=0,
        wins_seat1=1,
        wins_seat2=0,
    )

    def publish() -> Path:
        return h2h_schedule_module._write_block(cfg, result, schedule_path=schedule, roots=(11, 22))

    real_hash = authenticated_contract.sha256_file
    hashes = 0

    def count_hash(path: Path | str, **kwargs: Any) -> str:
        nonlocal hashes
        if Path(path) == schedule:
            hashes += 1
        return real_hash(path, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(authenticated_contract, "sha256_file", count_hash)
        scoped.setattr(release_identity, "sha256_file", count_hash)
        checkpoint = publish()
        assert hashes == 1
    checkpoint_seal = sidecar_path(checkpoint)
    saved = checkpoint.read_bytes(), checkpoint_seal.read_bytes()
    encode = authenticated_contract.AuthenticatedSidecar.canonical_bytes

    def assert_rejected_after_staging(source: Path, *, substitute: bool) -> None:
        original = source.read_bytes()
        # Change bytes without changing the file size or format.
        changed = original[:4] + bytes([original[4] ^ 1]) + original[5:]
        if source != schedule:
            # Keep precisely the same JSON and parsed contract.
            assert original.endswith(b"\n")
            changed = original[:-1] + b" "

        def mutate_after_staging(metadata: authenticated_contract.AuthenticatedSidecar) -> bytes:
            evidence = encode(metadata)
            if substitute:
                incoming = source.with_name("incoming")
                incoming.write_bytes(changed)
                incoming.replace(source)
            else:
                source.write_bytes(changed)
            return evidence

        try:
            with monkeypatch.context() as scoped:
                scoped.setattr(
                    authenticated_contract.AuthenticatedSidecar,
                    "canonical_bytes",
                    mutate_after_staging,
                )
                with pytest.raises(authenticated_contract.ArtifactMismatchError):
                    publish()
            assert source.read_bytes() == changed
            assert (checkpoint.read_bytes(), checkpoint_seal.read_bytes()) == saved
        finally:
            source.write_bytes(original)

    assert_rejected_after_staging(schedule, substitute=False)
    assert_rejected_after_staging(sidecar_path(schedule), substitute=False)
    assert_rejected_after_staging(schedule, substitute=True)
    if os.name == "nt":
        install = authenticated_contract.publish_staged_file_atomic
        attempted_replacement = False

        def try_replace_before_seal(staged: Path | str, destination: Path | str) -> None:
            nonlocal attempted_replacement
            if destination == checkpoint_seal:
                for source in (schedule, sidecar_path(schedule)):
                    incoming = source.with_name("incoming")
                    incoming.write_bytes(source.read_bytes())
                    with pytest.raises(PermissionError):
                        incoming.replace(source)
                    incoming.unlink()
                attempted_replacement = True
            install(staged, destination)

        with monkeypatch.context() as scoped:
            scoped.setattr(
                authenticated_contract, "publish_staged_file_atomic", try_replace_before_seal
            )
            assert publish() == checkpoint
        assert attempted_replacement
        assert (checkpoint.read_bytes(), checkpoint_seal.read_bytes()) == saved


def test_resume_during_replacements_starts_at_smallest_unauthenticated_attempt(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path)
    _write_frozen_family(cfg, strategies=(1, 2))
    plan_oracle(cfg)
    calls = 0

    def interrupt_after_initial_attempts(
        block: dict[str, Any], _manifest: Path, _chunk: int
    ) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        target = int(block["n_completed_required"])
        if calls == 1:
            return {
                **block,
                "games_attempted": target,
                "games_completed": target - 1,
                "games_safety_limit": 1,
                "wins_seat1": target - 1,
                "wins_seat2": 0,
                "replacement_attempt_count": 0,
                "completion_status": CompletionState.PARTIAL_RESUMABLE.value,
            }
        raise RuntimeError("intentional replacement interruption")

    with pytest.raises(RuntimeError, match="replacement interruption"):
        execute_oracle(
            cfg,
            n_jobs=1,
            block_runner=interrupt_after_initial_attempts,
        )

    first_block = sorted(cfg.h2h_block_results_dir().glob("*.parquet"))[0]
    checkpoint = pq.read_table(first_block).to_pandas().iloc[0]
    target = int(checkpoint["n_completed_required"])
    assert checkpoint["games_attempted"] == target
    assert checkpoint["games_completed"] == target - 1
    assert checkpoint["authenticated_attempt_index_stop_exclusive"] == target
    assert checkpoint["completion_status"] == CompletionState.PARTIAL_RESUMABLE.value

    resumed_coordinates: list[int] = []

    def finish_from_checkpoint(
        block: dict[str, Any], _manifest: Path, _chunk: int
    ) -> dict[str, Any]:
        target = int(block["n_completed_required"])
        attempted = int(block.get("games_attempted", 0))
        if attempted:
            resumed_coordinates.append(attempted)
            assert attempted == target
            return {
                **block,
                "games_attempted": target + 1,
                "games_completed": target,
                "games_safety_limit": 1,
                "wins_seat1": int(block["wins_seat1"]) + 1,
                "wins_seat2": int(block["wins_seat2"]),
                "replacement_attempt_count": 1,
                "completion_status": "complete",
            }
        return {
            **block,
            "games_attempted": target,
            "games_completed": target,
            "games_safety_limit": 0,
            "wins_seat1": target,
            "wins_seat2": 0,
            "replacement_attempt_count": 0,
            "completion_status": "complete",
        }

    completed = execute_oracle(cfg, n_jobs=1, block_runner=finish_from_checkpoint)
    counts = pq.read_table(completed.order_counts).to_pandas()

    assert resumed_coordinates == [target]
    replaced = counts.loc[counts["replacement_attempt_count"].eq(1)]
    assert len(replaced) == 1
    assert replaced.iloc[0]["games_attempted"] == target + 1
    assert replaced.iloc[0]["games_completed"] == target
    assert replaced.iloc[0]["games_safety_limit"] == 1


def test_interrupted_block_sidecar_publication_replays_only_that_coordinate(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path)
    _write_frozen_family(cfg, strategies=(1, 2))
    plan_oracle(cfg)

    initial = execute_oracle(
        cfg,
        n_jobs=1,
        block_runner=lambda block, _manifest, _chunk: {
            **block,
            "games_completed": int(block["n_completed_required"]),
            "wins_seat1": int(block["n_completed_required"]) // 2,
            "wins_seat2": int(block["n_completed_required"])
            - int(block["n_completed_required"]) // 2,
        },
    )
    interrupted_path = initial.block_paths[1]
    interrupted_block_id = str(pq.read_table(interrupted_path).to_pandas().iloc[0]["block_id"])
    sidecar_path(interrupted_path).unlink()
    replayed: list[str] = []

    def replay_one(
        block: dict[str, Any],
        _manifest: Path,
        _chunk: int,
    ) -> dict[str, Any]:
        replayed.append(str(block["block_id"]))
        games = int(block["n_completed_required"])
        return {
            **block,
            "games_completed": games,
            "wins_seat1": games,
            "wins_seat2": 0,
        }

    recovered = execute_oracle(cfg, n_jobs=1, block_runner=replay_one)

    assert replayed == [interrupted_block_id]
    validate_artifact_sidecar(interrupted_path)
    replaced = pq.read_table(interrupted_path).to_pandas().iloc[0]
    assert replaced["wins_seat1"] == replaced["games_completed"]
    assert len(recovered.block_paths) == 4


def test_always_noncompleted_blocks_stop_at_frozen_attempt_cap(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _write_frozen_family(cfg, strategies=(1, 2))
    plan_oracle(cfg)
    calls = 0

    def always_safety_limit(block: dict[str, Any], _manifest: Path, _chunk: int) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        cap = int(block["max_attempts"])
        target = int(block["n_completed_required"])
        return {
            **block,
            "games_attempted": cap,
            "games_completed": 0,
            "games_safety_limit": cap,
            "wins_seat1": 0,
            "wins_seat2": 0,
            "replacement_attempt_count": cap - target,
            "completion_status": "unresolved_nonviable",
        }

    baseline_cfg = _cfg(tmp_path / "baseline")
    _write_frozen_family(baseline_cfg, strategies=(1, 2))
    plan_oracle(baseline_cfg)
    baseline = execute_oracle(
        baseline_cfg,
        n_jobs=1,
        block_runner=always_safety_limit,
    )
    calls = 0

    recorder = SupervisorHeartbeatRecorder(
        logging.getLogger("tests.h2h.nonviable_progress"),
        run="pair",
        interval_seconds=0.0,
    )
    scope = recorder.begin_scope(
        "h2h_scope",
        run="pair",
        stage="h2h_execute",
        phase="action",
    )
    with use_supervisor_recorder(recorder, scope):
        artifacts = execute_oracle(
            cfg,
            n_jobs=1,
            block_runner=always_safety_limit,
        )
    counts = pq.read_table(artifacts.order_counts).to_pandas()
    state = json.loads(artifacts.execution_state.read_text(encoding="utf-8"))

    assert calls == len(counts) == 4
    assert counts["completion_status"].eq("unresolved_nonviable").all()
    assert (counts["games_attempted"] == counts["max_attempts"]).all()
    assert counts["games_completed"].eq(0).all()
    assert (
        counts["replacement_attempt_count"]
        == counts["max_attempts"] - counts["n_completed_required"]
    ).all()
    assert state["unresolved_block_count"] == 4
    assert state["substantive_status"] == "unresolved_nonviable"
    assert artifacts.order_counts.read_bytes() == baseline.order_counts.read_bytes()
    assert [path.read_bytes() for path in artifacts.block_paths] == [
        path.read_bytes() for path in baseline.block_paths
    ]
    completed = cast(dict[str, dict[str, object]], recorder.summary()["completed_progress"])
    summary = completed["h2h_scope:h2h_execute"]
    assert summary["nonviable_blocks"] == 4
    assert summary["completed_blocks"] == 4
    assert summary["executor_generations"] == 0
    assert summary["executor_construction_seconds"] == 0.0
    assert summary["executor_shutdown_seconds"] == 0.0
    assert summary["reconciled_from"] == "authenticated_h2h_block_checkpoints"
    scope.finish(status="success")
    recorder.close()


def test_engine_block_oracle_excludes_safety_attempt_and_uses_replacement_coordinate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outcomes = {
        0: {"termination_status": "safety_limit", "winner_seat": None},
        1: {"termination_status": "completed", "winner_seat": "P1"},
        2: {"termination_status": "completed", "winner_seat": "P2"},
    }
    observed_attempts: list[int] = []

    monkeypatch.setattr(h2h_schedule_module.pd, "read_parquet", lambda _path: pd.DataFrame())
    monkeypatch.setattr(
        h2h_schedule_module,
        "parse_strategy_identifier",
        lambda value, *, manifest: value,
    )

    def fake_play_game(
        _seed: int,
        _strategies: list[object],
        *,
        provenance: dict[str, Any],
        player_rng_coordinates: object,
    ) -> dict[str, object]:
        del player_rng_coordinates
        attempt = int(provenance["attempt_index"])
        observed_attempts.append(attempt)
        return outcomes[attempt]

    monkeypatch.setattr(h2h_schedule_module, "_play_game", fake_play_game)
    block = {
        "family_hash": "a" * 64,
        "schedule_hash": "b" * 64,
        "block_id": "block",
        "pair_id": 0,
        "strategy_a": 1,
        "strategy_b": 2,
        "root_seed": 11,
        "root_index": 0,
        "order": 0,
        "order_label": "a_b",
        "seat1_strategy": 1,
        "seat2_strategy": 2,
        "n_completed_required": 2,
        "max_attempts": 4,
        "max_attempt_multiplier": 2.0,
        "rng_scheme_version": 2,
        "rng_purpose_namespace": int(RandomPurpose.H2H_GAME),
        "outcome_schema_version": 2,
        "h2h_method_version": 2,
        "score_test_id": SCORE_TEST_ID,
    }

    partial = h2h_schedule_module._simulate_block(block, Path("unused"), 2)
    completed = h2h_schedule_module._simulate_block(partial, Path("unused"), 2)

    assert observed_attempts == [0, 1, 2]
    assert partial["games_attempted"] == 2
    assert partial["games_completed"] == 1
    assert partial["games_safety_limit"] == 1
    assert partial["completion_status"] == CompletionState.PARTIAL_RESUMABLE.value
    assert completed["games_attempted"] == 3
    assert completed["games_completed"] == 2
    assert completed["games_safety_limit"] == 1
    assert completed["wins_seat1"] == 1
    assert completed["wins_seat2"] == 1
    assert completed["replacement_attempt_count"] == 1
    assert completed["authenticated_attempt_index_stop_exclusive"] == 3
    assert completed["completion_status"] == "complete"


def test_worker_initializer_caches_immutable_strategy_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker parses the immutable strategy artifact once, not once per chunk."""

    from farkle.simulation.strategies import ThresholdStrategy, build_strategy_manifest

    manifest = build_strategy_manifest([ThresholdStrategy(strategy_id=sid) for sid in (1, 2)])
    mapping = h2h_schedule_module.canonical_strategy_mapping(manifest, [1, 2])
    reads: list[Path] = []
    observed_manifests: list[pd.DataFrame] = []

    def fake_read(path: Path, **kwargs: Any) -> pd.DataFrame:
        reads.append(path)
        return manifest

    monkeypatch.setattr(h2h_schedule_module.pd, "read_parquet", fake_read)
    monkeypatch.setattr(h2h_schedule_module, "apply_native_thread_limits", lambda _policy: None)
    monkeypatch.setattr(
        h2h_schedule_module,
        "_simulate_block_from_manifest",
        lambda block, cached_manifest, _chunk, _profile: (
            observed_manifests.append(cached_manifest) or dict(block)
        ),
    )
    cfg = AppConfig()
    cfg.set_resource_limiter_mode("disabled")
    expected = cfg.stage_config_sha("h2h_execute")
    h2h_schedule_module._H2H_WORKER_MANIFEST = None
    h2h_schedule_module._H2H_WORKER_MANIFEST_PATH = None
    h2h_schedule_module._initialize_h2h_worker(
        Path("canonical.parquet"), None, object(), mapping, cfg, expected
    )
    h2h_schedule_module._initialize_h2h_worker(
        Path("canonical.parquet"), None, object(), mapping, cfg, expected
    )

    block = {"block_id": "first"}
    previous, first = h2h_schedule_module._simulate_cached_block((block, 10))
    _, second = h2h_schedule_module._simulate_cached_block((block, 10))
    assert previous == block
    assert first["_h2h_worker_initializer_load"] == 1
    assert second["_h2h_worker_initializer_load"] == 0
    assert first["_h2h_worker_pid"] == second["_h2h_worker_pid"]
    assert reads == [Path("canonical.parquet")]
    assert len(observed_manifests) == 2
    assert all(observed is manifest for observed in observed_manifests)


def test_real_h2h_heartbeats_report_executor_topology_and_preserve_outcomes(
    tmp_path, monkeypatch, caplog
):
    from tests.helpers.artifact_sidecars import (
        clean_test_code_identity,
    )

    from farkle.simulation.game_profile import GameProfile

    profile = GameProfile(default_target_score=100, default_max_rounds=200)
    outputs = []
    for workers in (1, 2):
        cfg = _cfg(tmp_path / f"workers_{workers}")
        cfg._code_identity = clean_test_code_identity()
        cfg._game_profile_sha256 = profile.sha256
        cfg.head2head.n_jobs = 0  # Preserve the original automatic-worker request.
        cfg.resources.logical_cpu_budget = workers
        cfg.head2head.family_alpha = 0.5
        cfg.head2head.target_power = 0.1
        cfg.head2head.practical_delta = 0.2
        _write_frozen_family(cfg, strategies=(1, 2))
        plan_h2h_schedule(cfg)
        schedule = pq.read_table(cfg.h2h_block_manifest_path()).to_pylist()
        committed: dict[str, str] = {}
        writes = h2h_schedule_module._write_block
        process_map = h2h_schedule_module.process_map
        repeated_notifications = 0
        logger = logging.getLogger(f"tests.h2h.topology_{workers}")
        snapshots = []
        recorder = SupervisorHeartbeatRecorder(
            logger,
            run="pair",
            interval_seconds=45,
            autostart=False,
            resource_sampler=lambda: {},
            heartbeat_sink=snapshots.append,
        )
        scope = recorder.begin_scope("h2h", run="pair", stage="h2h_execute", phase="action")
        original_update = recorder.update_scope

        def record_write(current_cfg, row, *, _write=writes, _committed=committed, **kwargs):
            path = _write(current_cfg, row, **kwargs)
            _committed[str(row["block_id"])] = str(row["completion_status"])
            return path

        def repeat_notifications(*args, progress_callback, _process_map=process_map, **kwargs):
            def report(event):
                nonlocal repeated_notifications
                progress_callback(event)
                if event["event"] == "waiting_on_futures":
                    progress_callback(event)
                    repeated_notifications += 1

            return _process_map(*args, progress_callback=report, **kwargs)

        def update_and_emit(
            *args,
            _update=original_update,
            _recorder=recorder,
            _schedule=schedule,
            _committed=committed,
            **kwargs,
        ):
            progress = kwargs.get("progress")
            if kwargs.get("phase") == "h2h_execution" and progress is not None:
                assert progress["completed_pairs"] == _recount_terminal_pairs(_schedule, _committed)
            updated = _update(*args, **kwargs)
            _recorder.emit_if_due(force=True)
            return updated

        with monkeypatch.context() as patch, caplog.at_level(logging.INFO, logger=logger.name):
            patch.setattr(h2h_schedule_module, "_write_block", record_write)
            patch.setattr(h2h_schedule_module, "process_map", repeat_notifications)
            patch.setattr(recorder, "update_scope", update_and_emit)
            with use_supervisor_recorder(recorder, scope):
                artifacts = execute_h2h_schedule(cfg, oracle_game_profile=profile)
        scope.finish(status="success")
        recorder.close()
        outputs.append(pq.read_table(artifacts.order_counts).to_pandas())
        progress = [active["progress"] for s in snapshots for active in s["active_scopes"]]
        busy = [p for p in progress if p.get("scheduler_event") == "waiting_on_futures"]
        if workers == 2:
            assert busy
            assert repeated_notifications > 0
            for p in busy:
                assert p["requested_workers"] == 0
                assert p["resolved_workers"] == p["created_workers"] == p["live_workers"] == 2
                assert p["executor_mode"] == "process_pool"
                assert p["pending_work_units"] == p["in_flight_work_units"] == p["pending_futures"]
                assert p["pending_work_units"] > 0
            messages = [r.getMessage() for r in caplog.records if r.name == logger.name]
            assert any("workers=2/2/2 requested=0 mode=process_pool" in m for m in messages)
        finished = [p for p in progress if p.get("scheduler_event") == "executor_complete"]
        assert finished
        for p in finished:
            assert p["resolved_workers"] == workers
            assert p["live_workers"] == 0
            assert p["created_workers"] == (2 if workers == 2 else 0)
            assert p["executor_mode"] == ("process_pool" if workers == 2 else "intentional_serial")
            assert p["pending_work_units"] == p["in_flight_work_units"] == 0
        assert progress[-1]["live_workers"] == 0
    pd.testing.assert_frame_equal(outputs[0], outputs[1])


def test_worker_rejects_mismatched_loaded_definitions_before_the_first_game(monkeypatch):
    from farkle.simulation.strategies import ThresholdStrategy, build_strategy_manifest
    from farkle.utils import scientific_identity

    manifest = build_strategy_manifest([ThresholdStrategy(strategy_id=1)])
    authorized = h2h_schedule_module.canonical_strategy_mapping(manifest, [1])
    different = manifest.assign(score_threshold=manifest["score_threshold"] + 100)
    monkeypatch.setattr(h2h_schedule_module.pd, "read_parquet", lambda *a, **kw: different)
    monkeypatch.setattr(h2h_schedule_module, "_H2H_WORKER_MANIFEST", None)
    monkeypatch.setattr(scientific_identity, "stage_dependency_sha256", lambda *a, **kw: "a" * 64)
    for expected, reason in (("b" * 64, "scientific dependencies"), ("a" * 64, "strategy mapping")):
        with pytest.raises(ValueError, match=reason):
            h2h_schedule_module._initialize_h2h_worker(
                Path("strategy_manifest.parquet"), None, None, authorized, AppConfig(), expected
            )
        assert h2h_schedule_module._H2H_WORKER_MANIFEST is None


def test_large_h2h_execution_throttles_execution_state_rewrites(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _write_frozen_family(cfg, strategies=tuple(range(8)))
    plan_oracle(cfg)
    completed_counts_seen_by_runner: list[int] = []

    def fake_runner(block: dict[str, Any], _manifest: Path, _chunk: int) -> dict[str, Any]:
        state = json.loads(cfg.h2h_execution_state_path().read_text(encoding="utf-8"))
        completed_counts_seen_by_runner.append(int(state["completed_block_count"]))
        games = int(block["n_completed_required"])
        return {
            **block,
            "games_completed": games,
            "wins_seat1": games // 2,
            "wins_seat2": games - games // 2,
        }

    completed = execute_oracle(cfg, n_jobs=1, block_runner=fake_runner)

    assert len(completed.block_paths) == 112
    observed_checkpoints = sorted(set(completed_counts_seen_by_runner))
    assert observed_checkpoints == list(range(0, 111, 11))
    state = json.loads(cfg.h2h_execution_state_path().read_text(encoding="utf-8"))
    assert state["execution_state"] == CompletionState.COMPLETE_VALID.value
    assert state["completed_block_count"] == 112


def test_complete_execution_without_stamp_fast_finalizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path)
    _write_frozen_family(cfg, strategies=(1, 2))
    plan_oracle(cfg)

    completed = execute_oracle(
        cfg,
        n_jobs=1,
        block_runner=lambda block, _manifest, _chunk: {
            **block,
            "games_completed": int(block["n_completed_required"]),
            "wins_seat1": int(block["n_completed_required"]) // 2,
            "wins_seat2": int(block["n_completed_required"])
            - int(block["n_completed_required"]) // 2,
        },
    )
    done = cfg.stage_dir("h2h_execute") / "h2h_execute.done.json"
    done.unlink()
    original_output = completed.order_counts.read_bytes()
    original_state = completed.execution_state.read_bytes()
    real_read_table = h2h_schedule_module.pq.read_table

    def reject_block_parquet_reads(path: Path | str, *args: object, **kwargs: object) -> pa.Table:
        if Path(path).parent.name == "blocks":
            raise AssertionError("fast finalization reread an immutable block parquet")
        return real_read_table(path, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(h2h_schedule_module.pq, "read_table", reject_block_parquet_reads)

    recovered = execute_oracle(
        cfg,
        n_jobs=1,
        block_runner=lambda *_args: (_ for _ in ()).throw(
            AssertionError("fast finalization reran a completed H2H block")
        ),
    )

    assert done.exists()
    assert recovered.order_counts.read_bytes() == original_output
    assert recovered.execution_state.read_bytes() == original_state
