"""Bounded Phase D integration at the publication and recovery boundaries."""

from __future__ import annotations

import logging
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.helpers.artifact_sidecars import make_authenticated_v3_config
from tests.helpers.h2h_oracle import execute_oracle, plan_oracle, publish_fixture_family
from tests.integration.test_phase_c_statistical_pipeline import _publish_fixed_tournament

from farkle.analysis import h2h_schedule, ingest
from farkle.config import assign_config_sha
from farkle.utils import authenticated_contract, partitioned_stage, release_identity
from farkle.utils.artifact_contract import sha256_file, sidecar_path
from farkle.utils.schema_helpers import raw_simulation_schema_for
from farkle.utils.stage_completion import CompletionState
from farkle.utils.telemetry import SupervisorHeartbeatRecorder, use_supervisor_recorder


def _file_identities(paths: list[Path]) -> dict[Path, tuple[str, int]]:
    return {path: (sha256_file(path), path.stat().st_mtime_ns) for path in paths}


def test_phase_d_performance_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = make_authenticated_v3_config(tmp_path)
    cfg.sim.row_dir = Path("rows")
    cfg.ingest.n_jobs = cfg.analysis.n_jobs = 1
    cfg.screening.resolution_delta = 0.9
    cfg.screening.practical_delta_by_k = {2: 0.03}
    cfg.batching.target_batches = cfg.batching.min_shuffles_per_batch = 2
    cfg.head2head.family_alpha = 0.5
    cfg.head2head.target_power = 0.1
    cfg.head2head.practical_delta = 0.2
    cfg.head2head.total_game_cap = None
    cfg.resources.stage_batch_bytes["ingest"] = 1536
    assign_config_sha(cfg)
    roster = cfg.strategy_manifest_root_path()
    workload = cfg.simulation_workload_plan_path(2)
    schedule = cfg.h2h_block_manifest_path()
    output = cfg.ingested_rows_raw(2)
    inventory = cfg.ingest_manifest(2)

    original_guard = authenticated_contract._protected_publication_files
    guards: list[tuple[frozenset[Path], object]] = []

    @contextmanager
    def observe_guard(paths):
        members = tuple(Path(path) for path in paths)
        with original_guard(members) as check:
            guards.append((frozenset(path.absolute() for path in members), object()))
            try:
                yield check
            finally:
                guards.pop()

    def guard_for(*paths: Path) -> object:
        wanted = {path.absolute() for path in paths}
        for members, token in reversed(guards):
            if wanted <= members:
                return token
        pytest.fail(f"verification outside its required protection: {sorted(wanted)}")

    for module in (authenticated_contract, partitioned_stage, ingest):
        monkeypatch.setattr(module, "_protected_publication_files", observe_guard)

    shared_by_operation = {
        "publish_simulation_row_shard": {roster.absolute(), workload.absolute()},
        "simulate_root_order_block": {schedule.absolute()},
    }
    publication_guards: dict[str, set[object]] = {}
    publish = release_identity.publish_staged_v3_from_metadata
    hash_source = authenticated_contract.sha256_file

    def observed_publication(staged, final, metadata):
        targets = shared_by_operation.get(metadata.operation)
        if targets is None:
            return publish(staged, final, metadata)
        seen: Counter[Path] = Counter()
        tokens: set[object] = set()

        def observe_hash(path, **kwargs):
            candidate = Path(path).absolute()
            if candidate in targets:
                tokens.add(guard_for(candidate, sidecar_path(candidate)))
                seen[candidate] += 1
            return hash_source(path, **kwargs)

        with monkeypatch.context() as scoped:
            scoped.setattr(authenticated_contract, "sha256_file", observe_hash)
            scoped.setattr(release_identity, "sha256_file", observe_hash)
            sidecar = publish(staged, final, metadata)
        assert seen == Counter(targets)
        assert len(tokens) == 1
        history = publication_guards.setdefault(metadata.operation, set())
        assert history.isdisjoint(tokens)
        history.update(tokens)
        return sidecar

    monkeypatch.setattr(release_identity, "publish_staged_v3_from_metadata", observed_publication)
    _publish_fixed_tournament(cfg)
    row_dir = cfg.simulation_row_dir(2)
    assert row_dir is not None
    shards = sorted(row_dir.glob("rows_*.parquet"))
    assert len(shards) == len(publication_guards["publish_simulation_row_shard"]) == 4
    expected_rows = pa.concat_tables([pq.read_table(path) for path in shards])

    partition_passes: list[object] = []
    hash_partition = partitioned_stage._sha256_file

    def observed_partition_hash(path):
        if path == output:
            partition_passes.append(
                guard_for(output, sidecar_path(output), inventory, sidecar_path(inventory))
            )
        return hash_partition(path)

    def interrupt_ingest(*_args, **_kwargs):
        raise InterruptedError("after the ingest unit stamp")

    monkeypatch.setattr(partitioned_stage, "_sha256_file", observed_partition_hash)
    with monkeypatch.context() as scoped, caplog.at_level(logging.DEBUG, logger=ingest.__name__):
        scoped.setattr(partitioned_stage, "_publish_final_manifest", interrupt_ingest)
        with pytest.raises(InterruptedError, match="after the ingest unit stamp"):
            ingest.run(cfg)

    unit_files = [output, sidecar_path(output), partitioned_stage._stamp_path(output)]
    before_resume = _file_identities(unit_files)
    assert len(partition_passes) == 1
    peaks = [vars(r) for r in caplog.records if r.message == "Ingest shard Arrow buffer peaks"]
    slot = cfg.resources.stage_batch_bytes["ingest"] // 4
    assert len(peaks) == len(shards)
    for peak in peaks:
        assert 0 < peak["output_peak_bytes"] <= peak["decoded_peak_bytes"] <= slot
        assert 0 < peak["retained_peak_bytes"] <= slot
        assert 0 <= peak["slice_copy_peak_bytes"] <= slot
    assert pq.read_schema(output).equals(raw_simulation_schema_for(2), check_metadata=False)
    assert pq.read_table(output).equals(expected_rows)

    ingest.run(cfg)
    assert _file_identities(unit_files) == before_resume
    # One protected stamp observation, then independent resume, manifest
    # construction and manifest readback observations.
    assert len(partition_passes) == len(set(partition_passes)) == 4

    publish_fixture_family(cfg, [1, 2, 10], sources=(roster, output))
    plan_oracle(cfg)
    frozen = _file_identities(
        [
            schedule,
            sidecar_path(schedule),
            cfg.h2h_power_plan_path(),
            sidecar_path(cfg.h2h_power_plan_path()),
        ]
    )
    scheduled = pq.read_table(schedule).to_pylist()
    assert len(scheduled) == 6
    paths = {row["block_id"]: h2h_schedule._block_path(cfg, row) for row in scheduled}
    observed_status: dict[str, str] = {}
    progress_counts: list[int] = []
    interrupts = True
    publish_block = h2h_schedule._write_block

    def authenticate(path: Path) -> dict[str, Any]:
        seal = authenticated_contract.load_authenticated_sidecar(path)
        role = seal.source_artifacts[0].logical_role
        authenticated_contract.validate_authenticated_artifact_unbound(
            path, source_paths={role: schedule}
        )
        (row,) = pq.read_table(path).to_pylist()
        assert path == paths[row["block_id"]]
        return row

    def tracked_block(current_cfg, row, **kwargs):
        path = publish_block(current_cfg, row, **kwargs)
        durable = authenticate(path)
        observed_status[durable["block_id"]] = durable["completion_status"]
        return path

    def run_block(block, _manifest, _chunk):
        pair = block["pair_id"]
        order = block["order"]
        if pair == 1 and order == 0:
            if interrupts:
                raise InterruptedError("after the first terminal pair")
        else:
            assert interrupts == (pair == 0), "retry scheduled a previously terminal block"
        target = int(block["n_completed_required"])
        shortfall = pair == 0 and order == 1
        completed = 0 if shortfall else target
        attempts = int(block["max_attempts"]) if shortfall else target
        return dict(
            block,
            games_attempted=attempts,
            games_completed=completed,
            games_safety_limit=attempts - completed,
            wins_seat1=completed // 2,
            wins_seat2=completed - completed // 2,
        )

    recorder = SupervisorHeartbeatRecorder(
        logging.getLogger("tests.phase_d"), run="single_root", autostart=False
    )
    scope = recorder.begin_scope("phase_d", run="single_root", stage="h2h_execute", phase="action")
    update = recorder.update_scope

    def verify_progress(*args, **kwargs):
        payload = kwargs.get("progress")
        if kwargs.get("phase") == "h2h_execution" and payload is not None:
            independently_completed = sum(
                all(
                    observed_status.get(block["block_id"]) in ("complete", "unresolved_nonviable")
                    for block in scheduled
                    if block["pair_id"] == pair
                )
                for pair in {block["pair_id"] for block in scheduled}
            )
            assert payload["completed_pairs"] == independently_completed
            progress_counts.append(independently_completed)
        return update(*args, **kwargs)

    monkeypatch.setattr(h2h_schedule, "_write_block", tracked_block)
    monkeypatch.setattr(recorder, "update_scope", verify_progress)
    with use_supervisor_recorder(recorder, scope):
        with pytest.raises(InterruptedError, match="after the first terminal pair"):
            execute_oracle(cfg, n_jobs=1, block_runner=run_block)
        assert progress_counts[0] == 0 and progress_counts[-1] == 1
        reused = [path for path in paths.values() if path.is_file()]
        assert len(reused) == 2
        observed_status.clear()
        for path in reused:
            row = authenticate(path)
            observed_status[row["block_id"]] = row["completion_status"]
        saved = _file_identities([item for path in reused for item in (path, sidecar_path(path))])
        progress_counts.clear()
        interrupts = False
        result = execute_oracle(cfg, n_jobs=1, block_runner=run_block)

    scope.finish(status="success")
    recorder.close()
    assert progress_counts[0] == 1 and progress_counts[-1] == 3
    assert len(publication_guards["simulate_root_order_block"]) == 6
    assert _file_identities(list(saved)) == saved
    assert _file_identities(list(frozen)) == frozen
    actual = pq.read_table(result.order_counts).to_pylist()
    assert len(actual) == len(scheduled)
    for wanted, row in zip(scheduled, actual, strict=True):
        assert row["block_id"] == wanted["block_id"]
        shortfall = (wanted["pair_id"], wanted["order"]) == (0, 1)
        expected_completed = 0 if shortfall else wanted["n_completed_required"]
        expected_attempted = wanted["max_attempts"] if shortfall else expected_completed
        assert row["games_completed"] == expected_completed
        assert row["games_attempted"] == expected_attempted
        assert row["wins_seat1"] == expected_completed // 2
        assert row["wins_seat1"] + row["wins_seat2"] == expected_completed
        assert row["completion_status"] == ("unresolved_nonviable" if shortfall else "complete")
    final = h2h_schedule.read_json_artifact(result.execution_state)
    assert final["execution_state"] == CompletionState.COMPLETE_VALID.value
