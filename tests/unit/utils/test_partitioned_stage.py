from __future__ import annotations

import json
import logging
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from farkle.config import ResourcesConfig
from farkle.utils import parallel
from farkle.utils import partitioned_stage as partitioned_stage_module
from farkle.utils.authenticated_contract import CodeIdentity, CodeIdentityPolicy
from farkle.utils.parallel import ResourceSafetyError
from farkle.utils.partitioned_stage import (
    PartitionedStageError,
    PartitionedStageIdentity,
    PartitionedUnit,
    PartitionOutputFacts,
    PartitionOutputValidator,
    resolved_code_identity_sha256,
    run_partitioned_stage,
    validate_final_manifest,
)
from farkle.utils.random import RandomPurpose, coordinate_rng
from farkle.utils.scientific_files import ScientificDrift
from farkle.utils.telemetry import SupervisorHeartbeatRecorder, use_supervisor_recorder


def _identity() -> PartitionedStageIdentity:
    return PartitionedStageIdentity(
        stage_name="partitioned_stage",
        root_seed=41,
        input_identities=(("source", "a" * 64),),
        statistical_config_sha256="b" * 64,
        code_identity_sha256="c" * 64,
        schema_version=3,
        method_version=2,
    )


def _resources() -> ResourcesConfig:
    return ResourcesConfig(
        scheduler_memory_budget_mb=768,
        parent_process_memory_mb=192,
        logical_cpu_budget=4,
        native_threads_per_worker=1,
        estimated_worker_memory_mb={"partitioned_stage": 64},
        stage_batch_bytes={"partitioned_stage": 4096},
    )


def _unit_source():
    return (PartitionedUnit((index,), f"part-{index:03d}.bin") for index in range(12))


def _deterministic_writer(unit: PartitionedUnit, path: Path) -> None:
    coordinate = int(unit.key[0])
    rng = coordinate_rng(
        RandomPurpose.BOOTSTRAP,
        root_seed=41,
        replicate_index=coordinate,
    )
    value = int(rng.integers(0, 2**31))
    path.write_bytes(f"root=41;coordinate={coordinate};value={value}\n".encode())


def _interrupting_writer(unit: PartitionedUnit, path: Path) -> None:
    if unit.key == (2,):
        raise RuntimeError("simulated interruption")
    _deterministic_writer(unit, path)


class _FailOnceMemoryWriter:
    def __init__(self) -> None:
        self.failed = False

    def __call__(self, unit: PartitionedUnit, path: Path) -> None:
        if unit.key == (2,) and not self.failed:
            self.failed = True
            raise MemoryError("synthetic allocator exhaustion")
        _deterministic_writer(unit, path)


def _outputs(root: Path) -> dict[str, bytes]:
    return {
        path.name: path.read_bytes()
        for path in sorted((root / "units").glob("*.bin"), key=lambda item: item.name)
    }


def test_worker_count_invariance_and_deterministic_manifest_order(tmp_path: Path) -> None:
    serial_root = tmp_path / "serial"
    parallel_root = tmp_path / "parallel"
    serial = run_partitioned_stage(
        root=serial_root,
        identity=_identity(),
        unit_source=_unit_source,
        writer=_deterministic_writer,
        resources=_resources(),
        requested_workers=1,
    )
    parallel = run_partitioned_stage(
        root=parallel_root,
        identity=_identity(),
        unit_source=_unit_source,
        writer=_deterministic_writer,
        resources=_resources(),
        requested_workers=2,
        mp_start_method="spawn",
    )

    assert _outputs(serial_root) == _outputs(parallel_root)
    assert serial.manifest_sha256 == parallel.manifest_sha256
    lines = [json.loads(line) for line in serial.manifest_path.read_text().splitlines()]
    assert [line["unit_key"] for line in lines[1:-1]] == [[index] for index in range(12)]


def test_interruption_resume_reuses_only_authenticated_units(tmp_path: Path) -> None:
    root = tmp_path / "stage"
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_partitioned_stage(
            root=root,
            identity=_identity(),
            unit_source=_unit_source,
            writer=_interrupting_writer,
            resources=_resources(),
            requested_workers=1,
        )
    assert not (root / "partition_manifest.jsonl").exists()
    assert len(_outputs(root)) == 2
    orphan = root / "units" / "._partition_orphan"
    orphan.write_bytes(b"partial")

    resumed = run_partitioned_stage(
        root=root,
        identity=_identity(),
        unit_source=_unit_source,
        writer=_deterministic_writer,
        resources=_resources(),
        requested_workers=2,
        mp_start_method="spawn",
    )
    assert resumed.reused_units == 2
    assert resumed.completed_units == 10
    assert resumed.required_units == 12
    assert not orphan.exists()
    assert any(path.read_bytes() == b"partial" for path in (root / "quarantine").iterdir())


def test_resource_failure_retries_pending_units_once_with_identical_outputs(tmp_path: Path) -> None:
    recovered_root = tmp_path / "recovered"
    baseline_root = tmp_path / "baseline"
    result = run_partitioned_stage(
        root=recovered_root,
        identity=_identity(),
        unit_source=_unit_source,
        writer=_FailOnceMemoryWriter(),
        resources=_resources(),
        requested_workers=1,
    )
    baseline = run_partitioned_stage(
        root=baseline_root,
        identity=_identity(),
        unit_source=_unit_source,
        writer=_deterministic_writer,
        resources=_resources(),
        requested_workers=1,
    )

    assert len(result.execution_attempts) == 2
    assert result.execution_attempts[0]["failure_classification"] == "allocator_memory_error"
    assert result.execution_attempts[1]["outcome"] == "complete"
    assert _outputs(recovered_root) == _outputs(baseline_root)
    assert result.manifest_sha256 == baseline.manifest_sha256
    telemetry = json.loads((recovered_root / "_execution" / "execution_telemetry.json").read_text())
    assert telemetry["final_outcome"] == "complete"
    assert telemetry["attempts"][0]["worker_count"] == 1


def _over_budget_writer(unit: PartitionedUnit, path: Path) -> None:
    raise parallel.budget_admission_error(
        "Write Parquet footer",
        2048,
        1024,
        path=path,
        setting="resources.stage_batch_bytes.analysis",
        estimated=True,
    )


def test_deterministic_budget_failure_does_not_downshift(tmp_path: Path) -> None:
    with pytest.raises(parallel.ResourceFailureError, match="estimated requirement") as caught:
        run_partitioned_stage(
            root=tmp_path,
            identity=_identity(),
            unit_source=_unit_source,
            writer=_over_budget_writer,
            resources=_resources(),
            requested_workers=2,
        )
    assert caught.value.classification == "budget_admission_exceeded"
    assert caught.value.details["stage"] == "partitioned_stage"
    telemetry = json.loads((tmp_path / "_execution" / "execution_telemetry.json").read_text())
    assert telemetry["final_outcome"] == "resource_failure"
    assert len(telemetry["attempts"]) == 1
    assert telemetry["attempts"][0]["worker_count"] == 2
    assert telemetry["attempts"][0]["failure_details"]["requirement"] == 2048
    assert not (tmp_path / "partition_manifest.jsonl").exists()
    assert not list((tmp_path / "units").glob("*.bin"))


def test_resource_retry_halves_workers_and_skips_authenticated_units(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    worker_counts: list[int] = []
    executed_keys: list[list[tuple[int | str, ...]]] = []

    def fake_process_map(fn, items, *, n_jobs, **_kwargs):  # noqa: ANN001, ANN003
        worker_counts.append(int(n_jobs))
        this_attempt: list[tuple[int | str, ...]] = []
        executed_keys.append(this_attempt)
        iterator = iter(items)
        if len(worker_counts) == 1:
            task = next(iterator)
            this_attempt.append(task.unit.key)
            yield fn(task)
            raise parallel.ResourceFailureError("allocator_memory_error", "synthetic failure")
        for task in iterator:
            this_attempt.append(task.unit.key)
            yield fn(task)

    monkeypatch.setattr(partitioned_stage_module, "process_map", fake_process_map)
    root = tmp_path / "recovered"
    recorder = SupervisorHeartbeatRecorder(
        logging.getLogger("tests.partitioned.retry_progress"),
        run="retry",
        interval_seconds=0.0,
    )
    scope = recorder.begin_scope(
        "retry_scope",
        run="retry",
        stage="partitioned_stage",
        phase="action",
    )
    with use_supervisor_recorder(recorder, scope):
        result = run_partitioned_stage(
            root=root,
            identity=_identity(),
            unit_source=_unit_source,
            writer=_deterministic_writer,
            resources=_resources(),
            requested_workers=4,
            progress_total_units=12,
        )

    assert worker_counts == [4, 2]
    assert executed_keys[0] == [(0,)]
    assert executed_keys[1][0] == (1,)
    assert (0,) not in executed_keys[1]
    assert len(result.execution_attempts) == 2
    completed = cast(dict[str, dict[str, object]], recorder.summary()["completed_progress"])
    summary = next(iter(completed.values()))
    assert summary["retry_downshifted"] is True
    assert summary["effective_workers"] == 4
    scope.finish(status="success")
    recorder.close()


def test_process_workers_never_exceed_pending_units(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observed: list[tuple[int, int]] = []

    def fake_process_map(fn, items, *, n_jobs, **_kwargs):  # noqa: ANN001, ANN003
        tasks = list(items)
        observed.append((int(n_jobs), len(tasks)))
        for task in tasks:
            yield fn(task)

    monkeypatch.setattr(partitioned_stage_module, "process_map", fake_process_map)
    units = lambda: iter((PartitionedUnit((0,), "only.bin"),))  # noqa: E731
    result = run_partitioned_stage(
        root=tmp_path / "bounded",
        identity=_identity(),
        unit_source=units,
        writer=_deterministic_writer,
        resources=_resources(),
        requested_workers=4,
    )

    assert observed == [(1, 1)]
    assert result.execution_attempts[0]["worker_count"] == 1
    assert result.execution_attempts[0]["pending_units"] == 1


def test_non_resource_failure_is_not_retried(tmp_path: Path) -> None:
    root = tmp_path / "stage"
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_partitioned_stage(
            root=root,
            identity=_identity(),
            unit_source=_unit_source,
            writer=_interrupting_writer,
            resources=_resources(),
            requested_workers=1,
        )
    telemetry = json.loads((root / "_execution" / "execution_telemetry.json").read_text())
    assert telemetry["final_outcome"] == "non_resource_failure"
    assert len(telemetry["attempts"]) == 1


def test_corrupt_and_missing_units_are_quarantined_and_rebuilt(tmp_path: Path) -> None:
    root = tmp_path / "stage"
    run_partitioned_stage(
        root=root,
        identity=_identity(),
        unit_source=_unit_source,
        writer=_deterministic_writer,
        resources=_resources(),
        requested_workers=1,
    )
    (root / "units" / "part-001.bin").write_bytes(b"corrupt")
    (root / "units" / "part-002.bin.unit.done.json").unlink()

    repaired = run_partitioned_stage(
        root=root,
        identity=_identity(),
        unit_source=_unit_source,
        writer=_deterministic_writer,
        resources=_resources(),
        requested_workers=1,
    )
    assert repaired.reused_units == 10
    assert repaired.completed_units == 2
    assert validate_final_manifest(
        repaired.manifest_path,
        root=root,
        identity=_identity(),
        unit_source=_unit_source,
    ) == (repaired.manifest_sha256, 12)
    assert any((root / "quarantine").iterdir())


def test_malformed_and_tampered_unit_stamps_fail_manifest_validation_and_resume(
    tmp_path: Path,
) -> None:
    root = tmp_path / "stage"
    initial = run_partitioned_stage(
        root=root,
        identity=_identity(),
        unit_source=_unit_source,
        writer=_deterministic_writer,
        resources=_resources(),
        requested_workers=1,
    )
    malformed = root / "units" / "part-001.bin.unit.done.json"
    tampered = root / "units" / "part-002.bin.unit.done.json"
    malformed.write_text("{not-json", encoding="utf-8")
    payload = json.loads(tampered.read_text(encoding="utf-8"))
    payload["output_sha256"] = "0" * 64
    tampered.write_text(json.dumps(payload), encoding="utf-8")

    assert (
        validate_final_manifest(
            initial.manifest_path,
            root=root,
            identity=_identity(),
            unit_source=_unit_source,
        )
        is None
    )
    repaired = run_partitioned_stage(
        root=root,
        identity=_identity(),
        unit_source=_unit_source,
        writer=_deterministic_writer,
        resources=_resources(),
        requested_workers=1,
    )
    assert repaired.reused_units == 10
    assert repaired.completed_units == 2
    assert validate_final_manifest(
        repaired.manifest_path,
        root=root,
        identity=_identity(),
        unit_source=_unit_source,
    ) == (repaired.manifest_sha256, 12)


def test_identity_change_invalidates_every_unit(tmp_path: Path) -> None:
    root = tmp_path / "stage"
    run_partitioned_stage(
        root=root,
        identity=_identity(),
        unit_source=_unit_source,
        writer=_deterministic_writer,
        resources=_resources(),
        requested_workers=1,
    )
    changed = replace(_identity(), statistical_config_sha256="d" * 64)
    result = run_partitioned_stage(
        root=root,
        identity=changed,
        unit_source=_unit_source,
        writer=_deterministic_writer,
        resources=_resources(),
        requested_workers=1,
    )
    assert result.reused_units == 0
    assert result.completed_units == 12


def test_per_unit_input_identity_change_rewrites_only_that_unit(tmp_path: Path) -> None:
    root = tmp_path / "stage"

    def units(digest: str):
        return (
            PartitionedUnit((0,), "part-000.bin", (("source", "a" * 64),)),
            PartitionedUnit((1,), "part-001.bin", (("source", digest),)),
        )

    run_partitioned_stage(
        root=root,
        identity=_identity(),
        unit_source=lambda: iter(units("b" * 64)),
        writer=_deterministic_writer,
        resources=_resources(),
        requested_workers=1,
    )
    result = run_partitioned_stage(
        root=root,
        identity=_identity(),
        unit_source=lambda: iter(units("c" * 64)),
        writer=_deterministic_writer,
        resources=_resources(),
        requested_workers=1,
    )

    assert result.reused_units == 1
    assert result.completed_units == 1


def test_manifest_authenticates_validator_metadata(tmp_path: Path) -> None:
    root = tmp_path / "stage"

    def validator(unit: PartitionedUnit, output: Path) -> dict[str, int]:
        return {"coordinate": int(unit.key[0]), "bytes": output.stat().st_size}

    result = run_partitioned_stage(
        root=root,
        identity=_identity(),
        unit_source=_unit_source,
        writer=_deterministic_writer,
        resources=_resources(),
        requested_workers=1,
        validator=validator,
    )
    records = [json.loads(line) for line in result.manifest_path.read_text().splitlines()]

    assert records[1]["unit_metadata"]["coordinate"] == 0
    assert records[-2]["unit_metadata"]["coordinate"] == 11


@pytest.mark.skipif(os.name != "nt", reason="Windows share-deny handles")
def test_stamp_uses_one_protected_output_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unit = PartitionedUnit((0,), "part.bin")
    output = tmp_path / "units" / unit.relative_output
    auxiliary = tmp_path / "inventory"
    auxiliary.write_bytes(b"inventory")
    real_hash = partitioned_stage_module._sha256_file
    write_stamp = partitioned_stage_module._write_bytes_atomic
    hashes = 0
    observed: list[PartitionOutputFacts] = []

    def hash_output(path: Path) -> str:
        nonlocal hashes
        if path == output:
            hashes += 1
        return real_hash(path)

    def validate(_unit: PartitionedUnit, path: Path, facts: PartitionOutputFacts) -> bool:
        observed.append(facts)
        return path == output and facts.size_bytes == path.stat().st_size

    def try_replacements(path: Path, content: bytes, **kwargs) -> None:
        if path == partitioned_stage_module._stamp_path(output):
            for protected in (output, auxiliary):
                with pytest.raises(PermissionError), protected.open("r+b"):
                    pytest.fail("protected file admitted a write handle")
                replacement = protected.with_suffix(".incoming")
                replacement.write_bytes(protected.read_bytes())
                with pytest.raises(PermissionError):
                    replacement.replace(protected)
                replacement.unlink()
        write_stamp(path, content, **kwargs)

    monkeypatch.setattr(partitioned_stage_module, "_sha256_file", hash_output)
    monkeypatch.setattr(partitioned_stage_module, "_write_bytes_atomic", try_replacements)
    run_partitioned_stage(
        root=tmp_path,
        identity=_identity(),
        unit_source=lambda: (unit,),
        writer=_deterministic_writer,
        validator=PartitionOutputValidator(validate, lambda _: (auxiliary,)),
        resources=_resources(),
        requested_workers=1,
    )
    assert hashes == 3
    assert observed == [PartitionOutputFacts(output.stat().st_size, real_hash(output))] * 3


@pytest.mark.parametrize("boundary", ["after_stamp", "after_manifest"])
def test_fresh_manifest_pass_rejects_same_length_output_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    def units():
        return (PartitionedUnit((0,), "part-000.bin"), PartitionedUnit((1,), "part-001.bin"))

    def run():
        return run_partitioned_stage(
            root=tmp_path,
            identity=_identity(),
            unit_source=units,
            writer=_deterministic_writer,
            resources=_resources(),
            requested_workers=1,
        )

    output = tmp_path / "units" / "part-001.bin"
    manifest = tmp_path / "partition_manifest.jsonl"
    publish = partitioned_stage_module._publish_final_manifest
    original = b""

    def corrupt() -> None:
        nonlocal original
        original = output.read_bytes()
        damaged = original[:-1] + b"!"
        if boundary == "after_stamp":
            output.write_bytes(damaged)
        else:
            replacement = output.with_suffix(".incoming")
            replacement.write_bytes(damaged)
            replacement.replace(output)

    def publish_with_corruption(path: Path, **kwargs):
        if boundary == "after_stamp":
            corrupt()
        result = publish(path, **kwargs)
        if boundary == "after_manifest":
            corrupt()
        return result

    with monkeypatch.context() as scoped:
        scoped.setattr(partitioned_stage_module, "_publish_final_manifest", publish_with_corruption)
        with pytest.raises(
            PartitionedStageError, match="invalid during finalization|post-publication"
        ):
            run()
    assert original and output.stat().st_size == len(original)
    assert not manifest.exists()

    repaired = run()
    assert (repaired.reused_units, repaired.completed_units) == (1, 1)
    assert output.read_bytes() == original


def test_plain_validator_rechecks_stamp_when_output_cannot_be_protected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(_paths) -> None:
        raise ScientificDrift("test storage has no protection")

    calls = 0

    def validate(_unit: PartitionedUnit, output: Path) -> bool:
        nonlocal calls
        calls += 1
        return output.stat().st_size > 0

    monkeypatch.setattr(partitioned_stage_module, "_protected_publication_files", unavailable)
    run_partitioned_stage(
        root=tmp_path,
        identity=_identity(),
        unit_source=lambda: (PartitionedUnit((0,), "part.bin"),),
        writer=_deterministic_writer,
        resources=_resources(),
        requested_workers=1,
        validator=validate,
    )
    assert calls == 4


def test_resumable_identity_binds_full_dirty_code_fingerprint() -> None:
    first = CodeIdentity(
        commit="a" * 40,
        policy=CodeIdentityPolicy.DEVELOPMENT_DIRTY.value,
        state="development_dirty",
        dirty_fingerprint_sha256="b" * 64,
    )
    second = replace(first, dirty_fingerprint_sha256="c" * 64)

    assert resolved_code_identity_sha256(SimpleNamespace(_code_identity=first)) != (
        resolved_code_identity_sha256(SimpleNamespace(_code_identity=second))
    )


def test_unsorted_unit_enumeration_fails_closed(tmp_path: Path) -> None:
    def unsorted_units():
        return iter((PartitionedUnit((2,), "b.bin"), PartitionedUnit((1,), "a.bin")))

    with pytest.raises(PartitionedStageError, match="strictly increasing"):
        run_partitioned_stage(
            root=tmp_path / "stage",
            identity=_identity(),
            unit_source=unsorted_units,
            writer=_deterministic_writer,
            resources=_resources(),
            requested_workers=1,
        )


class _AbortingGuard:
    peak_rss_bytes = 949 * 1024 * 1024

    def __init__(self) -> None:
        self.calls = 0

    def check_before_schedule(self, *, force: bool = False) -> int:
        self.calls += 1
        if not force and self.calls >= 2:
            raise ResourceSafetyError("synthetic RSS abort")
        return self.peak_rss_bytes


def test_rss_abort_stops_submission_and_never_publishes_manifest(tmp_path: Path) -> None:
    root = tmp_path / "stage"
    with pytest.raises(ResourceSafetyError, match="synthetic RSS abort"):
        run_partitioned_stage(
            root=root,
            identity=_identity(),
            unit_source=_unit_source,
            writer=_deterministic_writer,
            resources=_resources(),
            requested_workers=1,
            memory_guard=_AbortingGuard(),  # type: ignore[arg-type]
        )
    assert not (root / "partition_manifest.jsonl").exists()


class _LateAbortingGuard:
    peak_rss_bytes = 951 * 1024 * 1024

    def __init__(self) -> None:
        self.forced_calls = 0

    def check_before_schedule(self, *, force: bool = False) -> int:
        if force:
            self.forced_calls += 1
            if self.forced_calls == 3:
                raise ResourceSafetyError("synthetic late RSS abort")
        return self.peak_rss_bytes


def test_valid_manifest_is_not_quarantined_for_a_late_soft_warning(tmp_path: Path) -> None:
    root = tmp_path / "stage"
    result = run_partitioned_stage(
        root=root,
        identity=_identity(),
        unit_source=_unit_source,
        writer=_deterministic_writer,
        resources=_resources(),
        requested_workers=1,
        memory_guard=_LateAbortingGuard(),  # type: ignore[arg-type]
    )
    assert result.manifest_path.exists()
    assert validate_final_manifest(
        result.manifest_path, root=root, identity=_identity(), unit_source=_unit_source
    ) == (result.manifest_sha256, 12)


def test_receded_soft_warning_allows_valid_manifest_publication(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    samples = iter((800, 700))
    monkeypatch.setattr(
        parallel,
        "process_tree_rss_bytes",
        lambda _pid=None: next(samples, 700) * 1024 * 1024,
    )
    monkeypatch.setattr(parallel.time, "sleep", lambda _seconds: None)
    guard = parallel.ProcessTreeMemoryGuard(
        aggregate_hard_limit_mb=2304,
        rss_warning_mb=768,
        sample_interval_seconds=0.001,
    )
    guard._monitor_started = True

    result = run_partitioned_stage(
        root=tmp_path / "stage",
        identity=_identity(),
        unit_source=_unit_source,
        writer=_deterministic_writer,
        resources=_resources(),
        requested_workers=1,
        memory_guard=guard,
    )

    assert result.manifest_path.exists()
    assert guard.warning_crossings == 1
