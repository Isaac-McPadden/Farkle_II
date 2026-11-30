"""Bounded Phase B witness from actual tournament rows through behavior reporting."""

from __future__ import annotations

import multiprocessing
import os
import pickle
from collections import Counter, defaultdict
from functools import wraps
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.helpers.artifact_sidecars import publish_v3_simulation_run
from tests.helpers.task7_fixture import publish_task7_parameter_fixture

from farkle.analysis import curate, ingest, seat_behavior
from farkle.analysis.all_player_metrics import build_all_player_batch_metrics
from farkle.analysis.behavior_reporting import task7_markdown, task7_summary
from farkle.analysis.outcome_publication import (
    build_outcome_distributions,
    validate_outcome_checkpoints,
)
from farkle.config import AppConfig, IOConfig, SimConfig, assign_config_sha
from farkle.game.engine import FarkleGame
from farkle.simulation import runner
from farkle.simulation.game_profile import GameProfile, TournamentMaxRoundsOverride
from farkle.simulation.strategies import parse_strategy_identifier
from farkle.utils import authenticated_contract
from farkle.utils.artifact_contract import sidecar_path
from farkle.utils.schema_helpers import project_seat_hot_dice

ROOT, K, GAMES = 41, 4, 16
COUNTS = (
    "hot_dice_opportunities",
    "actual_hot_dice_continuations",
    "automatic_hot_dice_continuations",
)
PROFILE = GameProfile(
    tournament_max_rounds_overrides=(TournamentMaxRoundsOverride(ROOT, K, 0, 0, 1),),
)


def _config(tmp_path: Path, name: str, workers: int) -> AppConfig:
    cfg = AppConfig(
        io=IOConfig(results_dir_prefix=tmp_path / name),
        sim=SimConfig(
            seed=ROOT,
            seed_list=[ROOT],
            n_players_list=[K],
            n_jobs=workers,
            mp_start_method="spawn",
            row_dir=Path("rows"),
            metric_chunk_dir=Path("chunks"),
            ckpt_every_sec=0,
            expanded_metrics=True,
            score_thresholds=[500],
            dice_thresholds=[1, 5],
            smart_five_opts=[False],
            smart_one_opts=[False],
            consider_score_opts=[True],
            consider_dice_opts=[True],
            auto_hot_dice_opts=[False, True],
            run_up_score_opts=[False],
        ),
    )
    cfg.ingest.n_jobs = cfg.analysis.n_jobs = workers
    cfg.screening.resolution_delta = 0.9
    cfg.batching.target_batches = 2
    cfg.batching.min_shuffles_per_batch = 4
    cfg._code_identity = authenticated_contract.producer_code_identity(cfg)
    assign_config_sha(cfg)
    return cfg


def _crash_before_final_seal(cfg: AppConfig) -> None:
    checkpoint = cfg.checkpoint_path(K)
    install = authenticated_contract.publish_staged_file_atomic
    process_map = runner.tournament_mod.parallel.process_map

    @wraps(process_map)
    def checked_map(*args, **kwargs):
        assert kwargs["n_jobs"] == 2
        yield from process_map(*args, **kwargs)

    def interrupt(staged, final):
        if (
            Path(final) == sidecar_path(checkpoint)
            and b"complete_aggregate" in checkpoint.read_bytes()
        ):
            os._exit(87)
        install(staged, final)

    runner.tournament_mod.parallel.process_map = checked_map
    authenticated_contract.publish_staged_file_atomic = interrupt
    runner.run_tournament(cfg, oracle_game_profile=PROFILE)


def _snapshot(paths):
    return {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths}


def _sealed_shards(folder: Path) -> tuple[Path, ...]:
    shards = tuple(sorted(folder.glob("*.parquet")))
    assert shards
    return tuple(path for shard in shards for path in (shard, sidecar_path(shard)))


def _read(path):
    authenticated_contract.validate_authenticated_artifact_unbound(path, validate_provenance=False)
    return pq.read_table(path)


def _publish_behavior(cfg):
    ingest.run(cfg)
    curate.run(cfg)
    build_outcome_distributions(cfg, K)
    build_all_player_batch_metrics(cfg, K)
    seat_behavior.build_seat_behavior(cfg, K)
    seat_behavior.build_equal_k_opportunity(cfg)
    publish_task7_parameter_fixture(cfg)
    report, sources = task7_summary(cfg, (ROOT,))
    assert cfg.seat_behavior_summaries_path(K) in sources
    return report


def _assert_reconciled(cfg, rows, roster, report):
    per_batch = defaultdict(list)
    per_seat = defaultdict(list)
    by_outcome = defaultdict(list)
    winners = defaultdict(list)
    for game in rows:
        status = game["termination_status"]
        for seat in range(1, K + 1):
            prefix = f"P{seat}_"
            sid = game[prefix + "strategy"]
            turns = game[prefix + "n_turns"]
            counts = tuple(game[prefix + metric] for metric in COUNTS)
            opportunities, actual, automatic = counts
            assert 0 <= automatic <= actual <= opportunities <= game[prefix + "rolls"]
            assert automatic == (actual if roster[sid]["auto_hot_dice"] else 0)
            per_batch[game["deterministic_batch_id"], sid].append(counts)
            by_outcome[status].append((turns, counts))
            for selection in (seat, 0):
                for conditioning in (status, "all_attempted"):
                    per_seat[conditioning, sid, selection].append((turns, counts))
            if game["winner_seat"] == f"P{seat}":
                winners[sid].append(counts)
    assert Counter(game["termination_status"] for game in rows) == {
        "completed": 15,
        "safety_limit": 1,
    }
    observed = list(_read(cfg.metrics_all_player_batch_path(K)).to_pylist())
    assert {(r["deterministic_batch_id"], r["strategy"]) for r in observed} == per_batch.keys()
    for row in observed:
        sample = per_batch[row["deterministic_batch_id"], row["strategy"]]
        for i, metric in enumerate(COUNTS):
            assert row[f"raw_{metric}_observations"] == len(sample)
            assert row[f"raw_{metric}_sum"] == sum(counts[i] for counts in sample)
            assert row[f"raw_{metric}_square_sum"] == sum(counts[i] ** 2 for counts in sample)

    checkpoint = runner.tournament_mod._read_checkpoint(cfg.checkpoint_path(K), cfg=cfg)
    assert checkpoint["outcome_counts"]["games_attempted"] == GAMES
    assert checkpoint["outcome_counts"]["games_safety_limit"] == 1
    for i, metric in enumerate(COUNTS):
        label = f"winner_{metric}"
        assert checkpoint["metric_sums"][label] == {
            sid: sum(counts[i] for counts in sample) for sid, sample in winners.items()
        }
        assert checkpoint["metric_square_sums"][label] == {
            sid: sum(counts[i] ** 2 for counts in sample) for sid, sample in winners.items()
        }

    summaries = {
        (row["conditioning"], row["strategy"], row["seat"], row["metric"]): row
        for row in _read(cfg.seat_behavior_summaries_path(K)).to_pylist()
    }
    assert len(summaries) > 0
    for status in ("completed", "safety_limit", "all_attempted"):
        for sid in roster:
            for seat in range(K + 1):
                sample = per_seat[status, sid, seat]
                _assert_rates(summaries, (status, sid, seat), sample)
    report_rows = {
        (r["conditioning"], r["metric"]): r for r in report["root_k_cells"][0]["behavior"]
    }
    _assert_rates(report_rows, ("completed",), by_outcome["completed"])
    _assert_rates(report_rows, ("safety_limit",), by_outcome["safety_limit"])
    _assert_rates(
        report_rows, ("all_attempted",), by_outcome["completed"] + by_outcome["safety_limit"]
    )
    total = tuple(
        sum(counts[i] for sample in per_batch.values() for counts in sample) for i in range(3)
    )
    assert 0 < total[2] < total[1] < total[0]
    return total


def _assert_rates(rows, key, sample):
    for i, metric in enumerate(COUNTS):
        numerator = sum(counts[i] for _, counts in sample)
        for unit, denominator in (
            ("turn", sum(turns for turns, _ in sample)),
            ("exposure", len(sample)),
        ):
            row = rows[(*key, f"{metric}_per_{unit}")]
            assert row["numerator"] == numerator
            assert row["denominator"] == denominator
            assert row["estimate"] == (numerator / denominator if denominator else None)


def _assert_historical_rejected(tmp_path, table, manifest):
    cfg = _config(tmp_path, "historical", 1)
    cfg.sim.metric_chunk_dir = None
    cfg.sim.expanded_metrics = False
    assign_config_sha(cfg)
    row = table.slice(0, 1).to_pylist()[0]
    strategies = tuple(
        parse_strategy_identifier(row[f"P{seat}_strategy"], manifest=manifest)
        for seat in range(1, K + 1)
    )
    old = table.slice(0, 1).drop(
        [f"P{seat}_{metric}" for seat in range(1, K + 1) for metric in COUNTS]
    )
    for seat in range(1, K + 1):
        rolls = f"P{seat}_rolls"
        roll_index = old.schema.get_field_index(rolls)
        old = old.set_column(
            roll_index, pa.field(rolls, pa.int16(), nullable=False), old[rolls].cast(pa.int16())
        )
        old = old.add_column(
            old.schema.get_field_index(f"P{seat}_n_turns"),
            pa.field(f"P{seat}_hot_dice", pa.int16(), nullable=False),
            pa.array([row[f"P{seat}_automatic_hot_dice_continuations"]], type=pa.int16()),
        )
    # Deliberately give the legacy columns a current seal to exercise shape admission.
    # The prior phases cover historical checkpoint and producer-version rejection.
    published = publish_v3_simulation_run(
        cfg, old, strategies=strategies, shuffle_seed=row["shuffle_seed"]
    )
    files = _snapshot(
        (
            published.shard,
            sidecar_path(published.shard),
            published.row_manifest,
            sidecar_path(published.row_manifest),
            published.completion,
        )
    )
    assert project_seat_hot_dice(_read(published.shard), 3).to_pylist() == [
        dict(zip(COUNTS, (None, None, 0), strict=True))
    ]
    assert project_seat_hot_dice(table.slice(0, 1), 3).to_pylist() == [dict.fromkeys(COUNTS, 0)]
    with pytest.raises(ValueError, match="noncanonical columns.*misses required columns"):
        ingest.run(cfg)
    assert not cfg.ingested_rows_raw(K).exists()
    assert _snapshot(files) == files


@pytest.mark.integration
def test_phase_b_raw_tournament_recovery_and_behavior(tmp_path, monkeypatch):
    serial = _config(tmp_path, "serial", 1)
    parallel = _config(tmp_path, "parallel", 2)
    challenges = []
    run_final_round = FarkleGame._run_final_round
    process_map = runner.tournament_mod.parallel.process_map

    def check_order(game, challengers, lead):
        trigger = next(i for i, player in enumerate(game.players) if player not in challengers)
        assert game.players[trigger].score == lead >= 10_000
        assert list(challengers) == game.players[trigger + 1 :] + game.players[:trigger]
        challenges.append(trigger)
        return run_final_round(game, challengers, lead)

    @wraps(process_map)
    def serial_map(*args, **kwargs):
        assert kwargs["n_jobs"] == 1
        yield from process_map(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(FarkleGame, "_run_final_round", check_order)
        patch.setattr(runner.tournament_mod.parallel, "process_map", serial_map)
        assert runner.run_tournament(serial, oracle_game_profile=PROFILE) == GAMES
    assert len(challenges) == GAMES - 1
    assert any(0 < trigger < K - 1 for trigger in challenges)

    child = multiprocessing.get_context("spawn").Process(
        target=_crash_before_final_seal, args=(parallel,)
    )
    child.start()
    try:
        child.join(300)
        assert child.exitcode == 87
    finally:
        if child.is_alive():
            child.kill()
            child.join()
        child.close()
    checkpoint = parallel.checkpoint_path(K)
    assert authenticated_contract.pending_publication_recovery(checkpoint)
    assert not sidecar_path(checkpoint).exists()
    assert not runner.simulation_done_path(parallel, K).exists()
    prior = checkpoint.parent / "_execution" / ("._previous_" + checkpoint.name)
    assert "partial_aggregate" in pickle.loads(prior.read_bytes())["meta"]
    rows_dir = parallel.simulation_row_dir(K)
    chunks_dir = runner._resolve_metric_chunk_dir(parallel, K)
    assert rows_dir is not None and chunks_dir is not None
    durable = _snapshot((*_sealed_shards(rows_dir), *_sealed_shards(chunks_dir)))
    parallel.sim.n_jobs = 1
    assign_config_sha(parallel)

    def no_replay(*_args, **_kwargs):
        pytest.fail("checkpoint recovery replayed a durable shuffle")

    with monkeypatch.context() as patch:
        patch.setattr(runner.tournament_mod, "_play_one_shuffle", no_replay)
        assert runner.run_tournament(parallel, oracle_game_profile=PROFILE) == GAMES
    assert not authenticated_contract.pending_publication_recovery(checkpoint)
    assert runner.simulation_is_complete(parallel, K)
    assert _snapshot(durable) == durable

    reports = [_publish_behavior(cfg) for cfg in (serial, parallel)]
    totals = _verify_outputs(tmp_path, serial, parallel, reports)
    print(
        f"Phase B witness: {GAMES} games per arm, hot-dice totals {totals}, "
        f"cyclic trigger seats {Counter(trigger + 1 for trigger in challenges)}"
    )


def _verify_outputs(tmp_path, serial, parallel, reports):
    paths = (
        lambda cfg: cfg.strategy_manifest_root_path(),
        lambda cfg: cfg.ingested_rows_raw(K),
        lambda cfg: cfg.ingested_rows_curated(K),
        lambda cfg: cfg.metrics_all_player_batch_path(K),
        lambda cfg: cfg.seat_behavior_batch_path(K),
        lambda cfg: cfg.seat_behavior_summaries_path(K),
        lambda cfg: cfg.turn_opportunity_path(K),
        lambda cfg: cfg.turn_opportunity_equal_k_path(),
    )
    for path_for in paths:
        expected, actual = path_for(serial), path_for(parallel)
        assert _read(actual).equals(_read(expected)), actual.name
        left, right = (
            authenticated_contract.load_authenticated_sidecar(p) for p in (expected, actual)
        )
        # Outcome receipts bind local paths and exact seals. Their lineage stays local
        # even when the published scientific tables and method are identical.
        assert left.artifact.content_sha256 == right.artifact.content_sha256, actual.name
        assert left.method_contract == right.method_contract
        assert left.versions == right.versions
        assert left.stage_identity.stage_config == right.stage_identity.stage_config
        roster_key = "ordered_builtin_roster_v1"
        assert (
            left.stage_identity.immutable_design_identities[roster_key]
            == right.stage_identity.immutable_design_identities[roster_key]
        )
    tables, raw_digests = [], []
    for cfg in (serial, parallel):
        assert validate_outcome_checkpoints(cfg.outcome_checkpoint_inventory_path(K))
        assert seat_behavior.validate_behavior_checkpoints(seat_behavior.behavior_paths(cfg, K)[-1])
        folder = cfg.simulation_row_dir(K)
        assert folder is not None
        shards = sorted(folder.glob("rows_*.parquet"))
        tables.append(pa.concat_tables([_read(path) for path in shards]))
        raw_digests.append(
            [
                authenticated_contract.load_authenticated_sidecar(path).artifact.content_sha256
                for path in shards
            ]
        )
        assert tables[-1].equals(pq.read_table(cfg.ingested_rows_raw(K)))
        assert tables[-1].equals(pq.read_table(cfg.ingested_rows_curated(K)))
    assert len(raw_digests[0]) == len(raw_digests[1]) == 8
    assert raw_digests[0] == raw_digests[1]
    assert tables[0].equals(tables[1])

    manifest = pq.read_table(serial.strategy_manifest_root_path()).to_pandas()
    roster = {r["strategy_id"]: r for r in manifest.to_dict(orient="records")}
    assert list(roster) == list(range(8))
    assert [r["dice_threshold"] for r in roster.values()] == [1] * 4 + [5] * 4
    totals = [
        _assert_reconciled(cfg, table.to_pylist(), roster, report)
        for cfg, table, report in zip((serial, parallel), tables, reports, strict=True)
    ]
    assert totals[0] == totals[1]
    assert reports[0]["root_k_cells"][0]["behavior"] == reports[1]["root_k_cells"][0]["behavior"]
    markdown = "\n".join(task7_markdown(reports[1]))
    assert all(f"{metric}_per_turn" in markdown for metric in COUNTS)
    _assert_historical_rejected(tmp_path, tables[0], manifest)
    return totals[0]
