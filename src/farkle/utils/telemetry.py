"""Parent-owned heartbeat and phase-timing telemetry.

The recorder in this module is deliberately operational.  It emits only to the
normal log stream and its state is not part of configuration, freshness, or
artifact identity.  Process workers must not own a recorder or emit heartbeat
records; later stage-specific progress can feed the parent through a bounded
channel without changing this ownership rule.
"""

from __future__ import annotations

import logging
import math
import multiprocessing as mp
import os
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from queue import Empty, Full
from typing import Any, cast

import psutil

from farkle.utils.parallel import (
    aggregate_memory_sample,
    process_tree_native_thread_count,
    process_tree_rss_bytes,
    resource_telemetry_v2,
)

HEARTBEAT_INTERVAL_SECONDS = 45.0
MAX_ACTIVE_TELEMETRY_SCOPES = 128
MAX_COMPLETED_PROGRESS_SUMMARIES = 128
MAX_PROGRESS_FIELDS = 64
WORKER_PROGRESS_QUEUE_CAPACITY = 256
MAX_WORKER_PROGRESS_EVENT_IDS = 250_000

MonotonicClock = Callable[[], float]
UtcClock = Callable[[], datetime]
Waiter = Callable[[threading.Event, float], bool]
ResourceSampler = Callable[[], Mapping[str, object]]
HeartbeatSink = Callable[[Mapping[str, object]], None]

_CURRENT_SUPERVISOR_RECORDER: ContextVar[SupervisorHeartbeatRecorder | None] = ContextVar(
    "farkle_current_supervisor_recorder",
    default=None,
)
_CURRENT_SUPERVISOR_SCOPE: ContextVar[SupervisorScope | None] = ContextVar(
    "farkle_current_supervisor_scope",
    default=None,
)
_WORKER_PROGRESS_ENDPOINT: WorkerProgressEndpoint | None = None
_WORKER_PROGRESS_SEQUENCE = 0


def _wait_for_event(event: threading.Event, timeout: float) -> bool:
    return event.wait(timeout)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _utc_text(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _duration_text(value: object) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
        return "?"
    seconds = int(value)
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def _heartbeat_progress_snapshot(
    progress: Mapping[str, object], *, elapsed_seconds: float, now: float
) -> dict[str, object]:
    """Show worker observations without promoting them to collected/durable totals.

    Workers report every shuffle, whereas the parent collects whole batches.
    These are overlapping counts: take their maximum, adding the resume baseline
    only to this executor's worker counts. A lossy telemetry queue can undercount
    observations but must never reduce the parent's collected totals.
    """

    snapshot = dict(progress)
    recovery = progress.get("recovery")
    if isinstance(recovery, Mapping):
        recovery = dict(recovery)
        started_recovery = recovery.pop("started_monotonic", now)
        ended_recovery = recovery.pop("ended_monotonic", now)
        elapsed = max(0.0, float(ended_recovery) - float(started_recovery))
        recovery["elapsed_seconds"] = elapsed
        if elapsed:
            recovery["bytes_per_second"] = int(recovery.get("bytes_processed", 0)) / elapsed
            recovery["rows_per_second"] = int(recovery.get("rows_replayed", 0)) / elapsed
        snapshot["recovery"] = recovery
    started = progress.get("observation_started_monotonic")
    if isinstance(started, (int, float)) and not isinstance(started, bool):
        elapsed_seconds = max(0.0, now - started)
    for unit in ("games", "shuffles"):
        reported = progress.get(f"worker_completed_{unit}")
        if not isinstance(reported, (int, float)) or isinstance(reported, bool):
            continue
        collected = progress.get(f"completed_{unit}", 0)
        starting = progress.get(f"starting_{unit}", 0)
        if not isinstance(collected, (int, float)) or not isinstance(starting, (int, float)):
            continue
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
            for value in (reported, collected, starting)
        ):
            continue
        observed = max(int(collected), int(starting) + int(reported))
        snapshot[f"observed_{unit}"] = observed
        if unit == "games":
            if "reused_attempted_games" in progress:
                snapshot["observed_newly_simulated_games"] = observed - int(starting)
            planned = progress.get("planned_games")
            if isinstance(planned, (int, float)) and planned > 0:
                snapshot["observed_percent_complete"] = 100.0 * observed / planned
                rate = (
                    max(0, observed - int(starting)) / elapsed_seconds
                    if elapsed_seconds > 0
                    else 0.0
                )
                snapshot["observed_games_per_second"] = rate
                snapshot["observed_eta_seconds"] = (
                    max(0, planned - observed) / rate if rate > 0 else None
                )
    return snapshot


def _heartbeat_message(
    active: Mapping[str, object],
    *,
    run_elapsed_seconds: float,
    scope_elapsed_seconds: float,
    resources: Mapping[str, object],
) -> str:
    """Render the primary operational state into the normal terminal message."""

    raw_progress = active.get("progress")
    progress = raw_progress if isinstance(raw_progress, Mapping) else {}
    stage = str(active.get("stage", "unknown"))
    phase = str(active.get("phase", stage))
    state = str(active.get("state", "working"))
    context_parts: list[str] = []
    seed = progress.get("root_seed", progress.get("seed"))
    if seed is not None:
        context_parts.append(f"seed={seed}")
    root_pair = progress.get("root_pair")
    if root_pair is not None:
        context_parts.append(f"roots={root_pair}")
    player_count = progress.get("current_player_count", progress.get("player_count"))
    if player_count is not None:
        context_parts.append(f"k={player_count}")
    execution_scope = progress.get("execution_scope")
    if execution_scope is not None:
        context_parts.append(f"scope={execution_scope}")
    parts = [f"Heartbeat: stage={stage}", f"phase={phase}", f"state={state}", *context_parts]

    if state == "waiting_for_operator":
        wait_seconds = cast(float, active.get("seconds_since_phase_change", 0.0))
        parts.extend(
            (
                f"operator_wait_elapsed={_duration_text(wait_seconds)}",
                f"run_elapsed={_duration_text(run_elapsed_seconds)}",
                str(progress.get("operator_reminder") or "Operator input required."),
            )
        )
        return " ".join(parts)

    recovering = phase.startswith("simulation_recovery_")
    recovery = progress.get("recovery")
    if recovering and isinstance(recovery, Mapping):
        parts.append(f"operation={recovery['operation']}")
        for counter, total in (
            ("files_checked", "total_files"),
            ("coordinates_checked", "total_coordinates"),
            ("aggregate_shuffles_restored", "total_coordinates"),
            ("rows_replayed", "total_rows"),
        ):
            value = recovery.get(counter, 0)
            if value or total in recovery:
                denominator = f"/{recovery[total]}" if total in recovery else ""
                parts.append(f"{counter}={value}{denominator}")
        if recovery.get("bytes_processed"):
            parts.append(f"bytes_processed={recovery['bytes_processed']}")
        if recovery.get("bytes_per_second"):
            parts.append(
                f"read_rate={float(recovery['bytes_per_second']) / (1024 * 1024):.1f} MiB/s"
            )
        if recovery.get("rows_per_second"):
            parts.append(f"replay_rate={float(recovery['rows_per_second']):.1f} rows/s")
    planned_games = None if recovering else progress.get("planned_games")
    parent_games = None if recovering else progress.get("completed_games")
    observed_games = None if recovering else progress.get("observed_games", parent_games)
    completed_games = (
        int(observed_games)
        if isinstance(observed_games, (int, float)) and not isinstance(observed_games, bool)
        else None
    )
    worker_ahead = (
        completed_games is not None
        and isinstance(parent_games, (int, float))
        and completed_games > parent_games
    )
    games_label = "observed_games" if worker_ahead else "games"
    determinate = False
    if isinstance(planned_games, (int, float)) and planned_games > 0:
        if completed_games is not None and 0 <= completed_games <= int(planned_games):
            determinate = True
            percent = 100.0 * completed_games / float(planned_games)
            parts.append(f"{games_label}={completed_games}/{int(planned_games)} ({percent:.1f}%)")
            if worker_ahead and isinstance(parent_games, (int, float)):
                parts.append(f"collected_games={int(parent_games)}")
        else:
            parts.append("games=indeterminate")
    elif completed_games is not None:
        parts.append(f"games={completed_games} (total indeterminate)")

    for completed_key, total_key, label in (
        ()
        if recovering
        else (
            ("completed_shuffles", "planned_shuffles", "shuffles"),
            ("completed_chunks", "planned_chunks", "chunks"),
            ("completed_chunks", "scheduled_chunks", "chunks"),
            ("durable_units", "total_units", "durable_units"),
        )
    ):
        observed_key = completed_key.replace("completed_", "observed_")
        completed_value = progress.get(observed_key, progress.get(completed_key))
        total_value = progress.get(total_key)
        if not (
            isinstance(completed_value, (int, float))
            and not isinstance(completed_value, bool)
            and isinstance(total_value, (int, float))
            and not isinstance(total_value, bool)
            and total_value >= 0
        ):
            continue
        if 0 <= completed_value <= total_value:
            display_label = "observed_shuffles" if label == "shuffles" and worker_ahead else label
            parts.append(f"{display_label}={int(completed_value)}/{int(total_value)}")
        else:
            parts.append(f"{label}=indeterminate")
        if label == "chunks":
            break

    recent_raw = progress.get("recent_games_per_second", 0.0)
    cumulative_raw = progress.get("cumulative_games_per_second", 0.0)
    recent = float(recent_raw) if isinstance(recent_raw, (int, float)) else 0.0
    cumulative = float(cumulative_raw) if isinstance(cumulative_raw, (int, float)) else 0.0
    observed_rate = progress.get("observed_games_per_second")
    if (
        not recovering
        and worker_ahead
        and isinstance(observed_rate, (int, float))
        and observed_rate > 0
    ):
        parts.append(f"rate={observed_rate:.1f}/s avg")
    elif not recovering and (recent > 0 or cumulative > 0):
        parts.append(f"rate={max(0.0, recent):.1f}/s recent,{max(0.0, cumulative):.1f}/s avg")
    eta = progress.get("observed_eta_seconds") if worker_ahead else progress.get("eta_seconds")
    eta_text = _duration_text(eta) if determinate else "?"
    if not recovering:
        parts.append(f"eta={eta_text if eta_text != '?' else 'indeterminate'}")
        if "reused_attempted_games" in progress:
            parts.append(f"reused_attempted_games={progress['reused_attempted_games']}")
        if "newly_simulated_games" in progress:
            parts.append(f"newly_simulated_games={progress['newly_simulated_games']}")

    requested = progress.get("requested_workers", "?")
    resolved = progress.get("resolved_workers", "?")
    created = progress.get("created_workers", 0)
    live = progress.get("live_workers", 0)
    pending = progress.get("pending_work_units", 0)
    in_flight = progress.get("in_flight_work_units", 0)
    checkpoint = progress.get("latest_checkpoint_utc") or "none"
    checkpoint_games = progress.get("latest_checkpoint_games", 0)
    rss = resources.get("process_tree_rss_bytes", 0)
    rss_mib = float(rss) / (1024 * 1024) if isinstance(rss, (int, float)) else 0.0
    if not recovering and any(
        value != default
        for value, default in ((requested, "?"), (resolved, "?"), (created, 0), (live, 0))
    ):
        parts.append(f"workers={live}/{created}/{resolved} requested={requested}")
        parts.append(
            f"mode={progress.get('executor_mode', 'unknown')} pending={pending} in_flight={in_flight}"
        )
    if not recovering and checkpoint != "none":
        parts.append(f"checkpoint={checkpoint}@{checkpoint_games}")
    peak_commit = resources.get("windows_job_committed_memory_peak_bytes")
    if isinstance(peak_commit, (float, int)):
        parts.append(f"windows_job_peak_committed_memory={peak_commit / (1024 * 1024):.1f} MiB")
    if resources.get("scheduler_backpressure_active"):
        parts.append("scheduler_backpressure=active")
    parts.extend(
        (
            f"process_tree_resident_memory={rss_mib:.1f} MiB",
            f"phase_elapsed={_duration_text(scope_elapsed_seconds)}",
            f"run_elapsed={_duration_text(run_elapsed_seconds)}",
        )
    )
    return " ".join(parts)


def sample_process_resource_state() -> dict[str, object]:
    """Return a read-only best-effort resource snapshot for standalone runs."""

    rss = process_tree_rss_bytes()
    native_threads = process_tree_native_thread_count()
    aggregate = aggregate_memory_sample()
    aggregate_current = None
    aggregate_peak = None
    aggregate_limit = None
    aggregate_source = None
    if aggregate is not None:
        aggregate_current = aggregate.current_bytes
        aggregate_peak = aggregate.peak_bytes
        aggregate_limit = aggregate.hard_limit_bytes
        aggregate_source = aggregate.source
    return resource_telemetry_v2(
        {
            "process_tree_rss_bytes": int(rss),
            "peak_process_tree_rss_bytes": int(rss),
            "native_threads": int(native_threads),
            "peak_native_threads": int(native_threads),
            "aggregate_memory_bytes": int(aggregate_current or 0),
            "aggregate_memory_current_bytes": aggregate_current,
            "peak_aggregate_memory_bytes": int(aggregate_peak or aggregate_current or 0),
            "windows_job_committed_memory_peak_bytes": (
                int(aggregate_peak or 0)
                if aggregate_source in {"windows_job", "windows_job_commit_peak"}
                else None
            ),
            "aggregate_memory_hard_limit_bytes": int(aggregate_limit or 0),
            "aggregate_memory_source": aggregate_source,
            "host_available_memory_bytes": int(psutil.virtual_memory().available),
            "warning_crossings": 0,
            "rss_warning_active": False,
            "rss_warning_threshold_bytes": None,
            "backpressure_seconds": 0.0,
            "near_hard_boundary": False,
            "monitoring_error": None,
        }
    )


@dataclass(frozen=True, slots=True)
class ScopeTimingSummary:
    """Serializable timing and resource summary for one supervisor scope."""

    scope: str
    run: str
    stage: str
    status: str
    started_utc: str
    ended_utc: str
    elapsed_seconds: float
    heartbeat_count: int
    resource_start: Mapping[str, object]
    resource_end: Mapping[str, object]
    telemetry_error: str | None = None
    recovery_phases: Mapping[str, object] | None = None

    def as_metadata(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""

        payload = asdict(self)
        if self.recovery_phases is None:
            payload.pop("recovery_phases")
        return payload


@dataclass(slots=True)
class _ActiveScope:
    scope: str
    run: str
    stage: str
    phase: str
    state: str
    started_at: float
    started_utc: datetime
    phase_changed_at: float
    heartbeat_count: int
    resource_start: Mapping[str, object]
    progress: dict[str, object]


@dataclass(frozen=True, slots=True)
class WorkerProgressEndpoint:
    """Pickleable, nonblocking worker endpoint for lossy operational updates."""

    queue: Any
    scope: str
    owner_pid: int

    def emit(
        self,
        phase: str,
        *,
        counters: Mapping[str, int | float] | None = None,
        state: str = "working",
        event_id: str | None = None,
        sequence: int | None = None,
    ) -> bool:
        """Try one bounded update; failure or queue pressure never affects work."""

        if os.getpid() == self.owner_pid:
            return False
        message = {
            "scope": self.scope,
            "phase": str(phase),
            "state": str(state),
            "worker_pid": os.getpid(),
            "counters": dict(counters or {}),
            "event_id": event_id,
            "sequence": sequence,
        }
        try:
            self.queue.put_nowait(message)
        except (Full, OSError, EOFError, ValueError, AssertionError):
            return False
        except BaseException:  # telemetry must not interrupt valid worker work
            return False
        return True


@dataclass(slots=True)
class _WorkerProgressChannel:
    queue: Any
    scope: str
    messages_received: int = 0
    unique_messages: int = 0
    duplicate_messages: int = 0
    seen_event_ids: set[str] = field(default_factory=set)


def install_worker_progress_endpoint(endpoint: WorkerProgressEndpoint | None) -> None:
    """Install a process-local nonlogging endpoint from a process-pool initializer."""

    global _WORKER_PROGRESS_ENDPOINT, _WORKER_PROGRESS_SEQUENCE
    _WORKER_PROGRESS_ENDPOINT = endpoint
    _WORKER_PROGRESS_SEQUENCE = 0
    if endpoint is not None:
        # A full/broken telemetry pipe must never delay worker shutdown.
        with suppress(Exception):
            endpoint.queue.cancel_join_thread()


def report_worker_progress(
    phase: str,
    *,
    counters: Mapping[str, int | float] | None = None,
    state: str = "working",
    event_id: str | None = None,
) -> bool:
    """Submit one optional worker update without logging or blocking."""

    global _WORKER_PROGRESS_SEQUENCE
    endpoint = _WORKER_PROGRESS_ENDPOINT
    if endpoint is None:
        return False
    _WORKER_PROGRESS_SEQUENCE += 1
    return endpoint.emit(
        phase,
        counters=counters,
        state=state,
        event_id=event_id,
        sequence=_WORKER_PROGRESS_SEQUENCE,
    )


@contextmanager
def use_supervisor_recorder(
    recorder: SupervisorHeartbeatRecorder | None,
    scope: SupervisorScope | None = None,
) -> Any:
    """Expose the parent recorder to nested stage code for this call context."""

    token = _CURRENT_SUPERVISOR_RECORDER.set(recorder)
    scope_token = _CURRENT_SUPERVISOR_SCOPE.set(scope)
    try:
        yield recorder
    finally:
        _CURRENT_SUPERVISOR_SCOPE.reset(scope_token)
        _CURRENT_SUPERVISOR_RECORDER.reset(token)


def current_supervisor_recorder() -> SupervisorHeartbeatRecorder | None:
    """Return the recorder bound by the parent StageRunner, if any."""

    recorder = _CURRENT_SUPERVISOR_RECORDER.get()
    if recorder is None or os.getpid() != recorder.owner_pid:
        return None
    return recorder


def current_supervisor_scope() -> SupervisorScope | None:
    """Return the StageRunner scope bound in the parent call context, if any."""

    if current_supervisor_recorder() is None:
        return None
    return _CURRENT_SUPERVISOR_SCOPE.get()


class SupervisorScope:
    """Handle for updating and finishing one recorder-owned scope."""

    def __init__(
        self,
        recorder: SupervisorHeartbeatRecorder,
        scope: str,
        *,
        registered: bool,
    ) -> None:
        self._recorder = recorder
        self.scope = scope
        self._registered = registered
        self._summary: ScopeTimingSummary | None = None
        self._recovery: dict[str, RecoveryProgress] = {}

    def update(
        self,
        *,
        phase: str,
        state: str = "working",
        progress: Mapping[str, object] | None = None,
    ) -> None:
        """Coalesce the latest scope state in the parent recorder."""

        if self._registered and self._summary is None:
            self._recorder.update_scope(
                self.scope,
                phase=phase,
                state=state,
                progress=progress,
            )

    def finish(self, *, status: str) -> ScopeTimingSummary:
        """Finish the scope idempotently and return its timing summary."""

        if self._summary is None:
            self._summary = self._recorder.finish_scope(
                self.scope,
                status=status,
                registered=self._registered,
            )
            if self._recovery:
                self._summary = replace(self._summary, recovery_phases=self.recovery_summary())
                self._recovery.clear()
        return self._summary

    def reset_recovery(self) -> None:
        self._recovery.clear()

    def recovery_summary(self) -> dict[str, dict[str, object]]:
        return {phase: progress.snapshot() for phase, progress in self._recovery.items()}


class RecoveryProgress:
    """Coalesce recovery counters into an existing supervisor scope."""

    def __init__(
        self, scope: SupervisorScope, phase: str, operation: str, **totals: object
    ) -> None:
        self.scope = scope
        self.phase = f"simulation_recovery_{phase}"
        self.started = self.last_update = float(scope._recorder._clock())
        self.counts: dict[str, Any] = {
            "version": 1,
            "operation": operation,
            "started_monotonic": self.started,
            "files_checked": 0,
            "coordinates_checked": 0,
            "rows_replayed": 0,
            "bytes_processed": 0,
            **totals,
        }
        scope._recovery[self.phase] = self
        self.publish()

    def advance(
        self, *, files: int = 0, coordinates: int = 0, rows: int = 0, byte_count: int = 0
    ) -> None:
        self.counts["files_checked"] += files
        self.counts["coordinates_checked"] += coordinates
        self.counts["rows_replayed"] += rows
        self.counts["bytes_processed"] += byte_count
        now = float(self.scope._recorder._clock())
        if now - self.last_update >= 1.0:
            self.publish()
            self.last_update = now

    def publish(self, *, state: str = "working", **progress: object) -> None:
        self.scope.update(
            phase=self.phase, state=state, progress={**progress, "recovery": dict(self.counts)}
        )

    def snapshot(self) -> dict[str, object]:
        result = _heartbeat_progress_snapshot(
            {"recovery": self.counts}, elapsed_seconds=0, now=float(self.scope._recorder._clock())
        )
        return cast(dict[str, object], result["recovery"])

    def finish(self, *, state: str = "working", **progress: object) -> None:
        self.counts["ended_monotonic"] = float(self.scope._recorder._clock())
        self.publish(state=state, **progress)


def observe_recovery(phase: str, operation: str, **totals: object) -> RecoveryProgress | None:
    scope = current_supervisor_scope()
    return RecoveryProgress(scope, phase, operation, **totals) if scope is not None else None


class SupervisorHeartbeatRecorder:
    """Emit one aggregate parent-process heartbeat at each bounded interval."""

    def __init__(
        self,
        logger: logging.Logger,
        *,
        run: str,
        interval_seconds: float = HEARTBEAT_INTERVAL_SECONDS,
        resource_sampler: ResourceSampler | None = None,
        heartbeat_sink: HeartbeatSink | None = None,
        clock: MonotonicClock = time.monotonic,
        utc_clock: UtcClock = _utc_now,
        waiter: Waiter = _wait_for_event,
        owner_pid: int | None = None,
        max_active_scopes: int = MAX_ACTIVE_TELEMETRY_SCOPES,
        autostart: bool = True,
    ) -> None:
        self._logger = logger
        self.run = run
        self.interval_seconds = max(0.0, float(interval_seconds))
        self._resource_sampler = resource_sampler or sample_process_resource_state
        self._heartbeat_sink = heartbeat_sink
        self._clock = clock
        self._utc_clock = utc_clock
        self._waiter = waiter
        self.owner_pid = os.getpid() if owner_pid is None else int(owner_pid)
        self._max_active_scopes = max(1, int(max_active_scopes))
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_at = float(self._clock())
        self._next_deadline = (
            self._started_at + self.interval_seconds if self.interval_seconds > 0 else math.inf
        )
        self._active: dict[str, _ActiveScope] = {}
        self._closed = False
        self._heartbeat_count = 0
        self._dropped_updates = 0
        self._errors: list[str] = []
        self._error_keys: set[str] = set()
        self._worker_channels: list[_WorkerProgressChannel] = []
        self._completed_progress: dict[str, dict[str, object]] = {}
        if autostart:
            self.start()

    def __enter__(self) -> SupervisorHeartbeatRecorder:
        self.start()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    @property
    def heartbeat_count(self) -> int:
        with self._lock:
            return self._heartbeat_count

    @property
    def active_scope_count(self) -> int:
        with self._lock:
            return len(self._active)

    @property
    def dropped_updates(self) -> int:
        with self._lock:
            return self._dropped_updates

    @property
    def telemetry_errors(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._errors)

    def start(self) -> None:
        """Start the single supervisor thread idempotently in the owner process."""

        if os.getpid() != self.owner_pid or self.interval_seconds <= 0:
            return
        with self._lock:
            if self._closed or (self._thread is not None and self._thread.is_alive()):
                return
            self._thread = threading.Thread(
                target=self._run,
                name="farkle-supervisor-heartbeat",
                daemon=True,
            )
            self._thread.start()

    def begin_scope(
        self,
        scope: str,
        *,
        run: str,
        stage: str,
        phase: str,
        state: str = "working",
        progress: Mapping[str, object] | None = None,
    ) -> SupervisorScope:
        """Register or replace one bounded, coalesced active scope."""

        now = float(self._clock())
        resource_start = self.resource_snapshot()
        registered = os.getpid() == self.owner_pid
        with self._lock:
            if (
                registered
                and scope not in self._active
                and len(self._active) >= self._max_active_scopes
            ):
                registered = False
                self._dropped_updates += 1
                self._record_error_locked(
                    "scope_capacity",
                    f"telemetry active-scope capacity {self._max_active_scopes} exceeded",
                )
            if registered:
                self._active[scope] = _ActiveScope(
                    scope=scope,
                    run=run,
                    stage=stage,
                    phase=phase,
                    state=state,
                    started_at=now,
                    started_utc=self._utc_clock(),
                    phase_changed_at=now,
                    heartbeat_count=0,
                    resource_start=resource_start,
                    progress=dict(list(dict(progress or {}).items())[:MAX_PROGRESS_FIELDS]),
                )
        return SupervisorScope(self, scope, registered=registered)

    def update_scope(
        self,
        scope: str,
        *,
        phase: str,
        state: str = "working",
        progress: Mapping[str, object] | None = None,
    ) -> bool:
        """Replace the latest state for a scope without accumulating events."""

        if os.getpid() != self.owner_pid:
            return False
        now = float(self._clock())
        with self._lock:
            active = self._active.get(scope)
            if active is None:
                self._dropped_updates += 1
                return False
            if active.phase != phase or active.state != state:
                active.phase = phase
                active.state = state
                active.phase_changed_at = now
            if progress is not None:
                merged = dict(active.progress)
                merged.update(dict(progress))
                active.progress = dict(list(merged.items())[:MAX_PROGRESS_FIELDS])
        return True

    def create_worker_progress_endpoint(
        self,
        scope: str,
        *,
        mp_context: Any,
        capacity: int = WORKER_PROGRESS_QUEUE_CAPACITY,
    ) -> WorkerProgressEndpoint | None:
        """Attach one bounded worker queue drained by this recorder's thread."""

        if os.getpid() != self.owner_pid:
            return None
        try:
            context = mp.get_context() if mp_context is None else mp_context
            queue = context.Queue(maxsize=max(1, int(capacity)))
        except BaseException as exc:  # telemetry setup cannot fail computation
            with self._lock:
                self._record_error_locked(
                    "worker_channel_create",
                    f"{type(exc).__name__}: {exc}",
                )
            return None
        with self._lock:
            self._worker_channels.append(_WorkerProgressChannel(queue=queue, scope=scope))
        return WorkerProgressEndpoint(queue=queue, scope=scope, owner_pid=self.owner_pid)

    def close_worker_progress_endpoint(
        self,
        endpoint: WorkerProgressEndpoint | None,
    ) -> None:
        """Drain and close one worker channel after its executor is quiescent."""

        if endpoint is None or os.getpid() != self.owner_pid:
            return
        self._drain_worker_progress()
        channel: _WorkerProgressChannel | None = None
        with self._lock:
            for candidate in self._worker_channels:
                if candidate.queue is endpoint.queue:
                    channel = candidate
                    self._worker_channels.remove(candidate)
                    break
        if channel is not None:
            with suppress(Exception):
                channel.queue.close()
            with suppress(Exception):
                channel.queue.join_thread()

    def record_completion_summary(
        self,
        scope: str,
        *,
        stage: str,
        summary: Mapping[str, object],
    ) -> None:
        """Retain and log one authoritative, bounded operational summary."""

        if os.getpid() != self.owner_pid:
            return
        payload = dict(list(summary.items())[:MAX_PROGRESS_FIELDS])
        with self._lock:
            if scope not in self._completed_progress and len(self._completed_progress) >= (
                MAX_COMPLETED_PROGRESS_SUMMARIES
            ):
                oldest = next(iter(self._completed_progress))
                self._completed_progress.pop(oldest, None)
                self._dropped_updates += 1
            self._completed_progress[scope] = payload
        with suppress(Exception):
            self._logger.info(
                "Pipeline progress summary",
                extra={
                    "telemetry_kind": "completion_summary",
                    "run": self.run,
                    "scope": scope,
                    "stage": stage,
                    "owner_pid": self.owner_pid,
                    "progress": payload,
                },
            )

    def finish_scope(
        self,
        scope: str,
        *,
        status: str,
        registered: bool = True,
    ) -> ScopeTimingSummary:
        """Remove a scope and return its immutable timing/resource summary."""

        ended_at = float(self._clock())
        ended_utc = self._utc_clock()
        resource_end = self.resource_snapshot()
        active: _ActiveScope | None = None
        if registered and os.getpid() == self.owner_pid:
            with self._lock:
                active = self._active.pop(scope, None)
        if active is None:
            return ScopeTimingSummary(
                scope=scope,
                run=self.run,
                stage=scope,
                status=status,
                started_utc=_utc_text(ended_utc),
                ended_utc=_utc_text(ended_utc),
                elapsed_seconds=0.0,
                heartbeat_count=0,
                resource_start={},
                resource_end=resource_end,
                telemetry_error="scope was not registered by the owner process",
            )
        return ScopeTimingSummary(
            scope=scope,
            run=active.run,
            stage=active.stage,
            status=status,
            started_utc=_utc_text(active.started_utc),
            ended_utc=_utc_text(ended_utc),
            elapsed_seconds=max(0.0, ended_at - active.started_at),
            heartbeat_count=active.heartbeat_count,
            resource_start=dict(active.resource_start),
            resource_end=resource_end,
            telemetry_error=self.telemetry_errors[-1] if self.telemetry_errors else None,
        )

    def resource_snapshot(self) -> dict[str, object]:
        """Sample resources without allowing telemetry failure to affect work."""

        try:
            return dict(self._resource_sampler())
        except Exception as exc:  # noqa: BLE001 - telemetry is non-authoritative
            message = f"{type(exc).__name__}: {exc}"
            should_warn = False
            with self._lock:
                should_warn = self._record_error_locked("resource_sampler", message)
            if should_warn and os.getpid() == self.owner_pid:
                with suppress(Exception):
                    self._logger.warning(
                        "Supervisor telemetry resource sampling failed",
                        extra={
                            "telemetry_kind": "telemetry_error",
                            "run": self.run,
                            "owner_pid": self.owner_pid,
                            "error": message,
                        },
                    )
            return {"monitoring_error": message}

    def emit_if_due(self, *, force: bool = False) -> bool:
        """Emit at most one aggregate heartbeat and advance missed deadlines."""

        if os.getpid() != self.owner_pid or self.interval_seconds <= 0:
            return False
        self._drain_worker_progress()
        now = float(self._clock())
        with self._lock:
            if not force and now < self._next_deadline:
                return False
            while self._next_deadline <= now:
                self._next_deadline += self.interval_seconds
            active_items = [self._active[key] for key in sorted(self._active)]
            if not active_items:
                return False
            for item in active_items:
                item.heartbeat_count += 1
            self._heartbeat_count += 1
            heartbeat_count = self._heartbeat_count
            active_payload: list[dict[str, Any]] = [
                {
                    "scope": item.scope,
                    "run": item.run,
                    "stage": item.stage,
                    "phase": item.phase,
                    "state": item.state,
                    "elapsed_seconds": max(0.0, now - item.started_at),
                    "seconds_since_phase_change": max(0.0, now - item.phase_changed_at),
                    "progress": _heartbeat_progress_snapshot(
                        item.progress, elapsed_seconds=max(0.0, now - item.started_at), now=now
                    ),
                }
                for item in active_items
            ]
        resources = self.resource_snapshot()
        primary = max(
            active_payload,
            key=lambda item: (
                item["state"] == "waiting_for_operator",
                len(item["progress"]),
                item["phase"] not in {"action", "working"},
                item["scope"],
            ),
        )
        extra: dict[str, Any] = {
            "telemetry_kind": "heartbeat",
            "run": primary["run"] if len(active_payload) == 1 else self.run,
            "scope": primary["scope"] if len(active_payload) == 1 else "aggregate",
            "stage": primary["stage"],
            "phase": primary["phase"],
            "state": primary["state"],
            "elapsed_seconds": max(0.0, now - self._started_at),
            "active_scope_count": len(active_payload),
            "active_scopes": active_payload,
            "owner_pid": self.owner_pid,
            "heartbeat_count": heartbeat_count,
            **resources,
        }
        try:
            message = _heartbeat_message(
                primary,
                run_elapsed_seconds=max(0.0, now - self._started_at),
                scope_elapsed_seconds=float(primary["elapsed_seconds"]),
                resources=resources,
            )
            self._logger.info(message, extra=extra)
            if self._heartbeat_sink is not None:
                self._heartbeat_sink(extra)
        except Exception as exc:  # noqa: BLE001 - logging cannot fail computation
            with self._lock:
                self._record_error_locked(
                    "heartbeat_logging",
                    f"{type(exc).__name__}: {exc}",
                )
            return False
        return True

    def summary(self) -> dict[str, object]:
        """Return bounded recorder state for the one final health publication."""

        with self._lock:
            return {
                "heartbeat_count": self._heartbeat_count,
                "dropped_updates": self._dropped_updates,
                "telemetry_errors": list(self._errors),
                "active_scope_count": len(self._active),
                "resource_summary": self.resource_snapshot(),
                "completed_progress": dict(self._completed_progress),
            }

    def close(self, *, status: str = "closed") -> float:
        """Stop the recorder and persist one terminal snapshot idempotently."""

        started = float(self._clock())
        with self._lock:
            if self._closed:
                return 0.0
            self._closed = True
            thread = self._thread
        self._stop.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(1.0, min(self.interval_seconds, 5.0)))
            if thread.is_alive():
                with self._lock:
                    self._record_error_locked(
                        "heartbeat_shutdown",
                        "supervisor heartbeat thread did not stop within the join timeout",
                    )
        self._drain_worker_progress()
        with self._lock:
            channels = list(self._worker_channels)
            self._worker_channels.clear()
            orphaned_scopes = len(self._active)
            self._active.clear()
            if orphaned_scopes:
                self._record_error_locked(
                    "orphaned_scopes",
                    f"telemetry closed with {orphaned_scopes} unfinished scope(s)",
                )
        for channel in channels:
            with suppress(Exception):
                channel.queue.close()
            with suppress(Exception):
                channel.queue.join_thread()
        if self._heartbeat_sink is not None and os.getpid() == self.owner_pid:
            try:
                self._heartbeat_sink(
                    {
                        **self.resource_snapshot(),
                        "telemetry_kind": "terminal",
                        "run": self.run,
                        "scope": "pipeline",
                        "stage": "pipeline",
                        "phase": "finished",
                        "state": status,
                        "status": status,
                        "elapsed_seconds": max(0.0, float(self._clock()) - self._started_at),
                        "active_scope_count": 0,
                        "active_scopes": [],
                        "owner_pid": self.owner_pid,
                        "heartbeat_count": self.heartbeat_count,
                        "dropped_updates": self.dropped_updates,
                        "telemetry_errors": list(self.telemetry_errors),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - telemetry cannot fail computation
                with self._lock:
                    self._record_error_locked(
                        "terminal_publication", f"{type(exc).__name__}: {exc}"
                    )
        return max(0.0, float(self._clock()) - started)

    def _run(self) -> None:
        while not self._stop.is_set():
            now = float(self._clock())
            timeout = max(0.0, self._next_deadline - now)
            if self._waiter(self._stop, timeout):
                return
            self.emit_if_due()

    def _record_error_locked(self, key: str, message: str) -> bool:
        if key in self._error_keys:
            return False
        self._error_keys.add(key)
        self._errors.append(message)
        return True

    def _drain_worker_progress(self) -> None:
        """Coalesce bounded worker messages into active parent scope snapshots."""

        if os.getpid() != self.owner_pid:
            return
        with self._lock:
            channels = list(self._worker_channels)
        for channel in channels:
            while True:
                try:
                    message = channel.queue.get_nowait()
                except Empty:
                    break
                except (OSError, EOFError, ValueError, AssertionError):
                    break
                except BaseException:
                    break
                if not isinstance(message, Mapping):
                    continue
                counters = message.get("counters")
                with self._lock:
                    active = self._active.get(channel.scope)
                    if active is None:
                        continue
                    channel.messages_received += 1
                    progress = dict(active.progress)
                    progress["worker_messages_received"] = channel.messages_received
                    raw_event_id = message.get("event_id")
                    worker_pid = int(message.get("worker_pid", 0))
                    sequence = message.get("sequence")
                    event_id = (
                        str(raw_event_id)
                        if isinstance(raw_event_id, str) and raw_event_id
                        else (f"{worker_pid}:{sequence}" if isinstance(sequence, int) else None)
                    )
                    if event_id is not None and event_id in channel.seen_event_ids:
                        channel.duplicate_messages += 1
                        progress["worker_duplicate_messages"] = channel.duplicate_messages
                        active.progress = dict(list(progress.items())[:MAX_PROGRESS_FIELDS])
                        continue
                    if event_id is not None:
                        if len(channel.seen_event_ids) >= MAX_WORKER_PROGRESS_EVENT_IDS:
                            self._dropped_updates += 1
                            self._record_error_locked(
                                "worker_event_capacity",
                                "worker progress event-id capacity exceeded",
                            )
                            continue
                        channel.seen_event_ids.add(event_id)
                    channel.unique_messages += 1
                    progress["worker_unique_messages"] = channel.unique_messages
                    progress["worker_last_phase"] = str(message.get("phase", "unknown"))
                    progress["worker_last_pid"] = worker_pid
                    if event_id is not None:
                        progress["worker_last_event_id"] = event_id
                    if isinstance(counters, Mapping):
                        for key, value in list(counters.items())[:MAX_PROGRESS_FIELDS]:
                            if isinstance(value, bool) or not isinstance(value, (int, float)):
                                continue
                            current = progress.get(str(key), 0)
                            if isinstance(current, (int, float)) and not isinstance(current, bool):
                                progress[str(key)] = current + value
                    active.progress = dict(list(progress.items())[:MAX_PROGRESS_FIELDS])


__all__ = [
    "HEARTBEAT_INTERVAL_SECONDS",
    "MAX_ACTIVE_TELEMETRY_SCOPES",
    "MAX_COMPLETED_PROGRESS_SUMMARIES",
    "WORKER_PROGRESS_QUEUE_CAPACITY",
    "ScopeTimingSummary",
    "SupervisorHeartbeatRecorder",
    "SupervisorScope",
    "WorkerProgressEndpoint",
    "current_supervisor_recorder",
    "current_supervisor_scope",
    "install_worker_progress_endpoint",
    "report_worker_progress",
    "sample_process_resource_state",
    "use_supervisor_recorder",
]
