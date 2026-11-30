# src/farkle/simulation/run_tournament.py
"""Parallel Monte-Carlo tournament driver.

This version keeps the original fast win-count loop used in the unit tests but
adds optional collection of richer statistics. When enabled the worker
processes accumulate running sums and sum-of-squares for a small set of metrics
so that per-strategy means and variances can be computed without storing every
row.  A parquet dump of all rows can also be requested via --row-dir.
"""

from __future__ import annotations

import hashlib
import logging
import pickle
import shutil
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import islice
from os import getpid
from pathlib import Path
from tempfile import SpooledTemporaryFile
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple, cast

import numpy as np
import pyarrow as pa
from pyarrow import parquet as pq

from farkle.config import AppConfig
from farkle.game.engine import TerminationStatus
from farkle.simulation.game_profile import GameProfile
from farkle.simulation.simulation import (
    PlayerRngCoordinates,
    _play_game,
    _prepare_public_helper_strategies,
    generate_strategy_grid,
    simulation_rows_to_table,
)
from farkle.simulation.strategies import (
    ThresholdStrategy,
    build_strategy_manifest,
    ordered_roster_digest,
)
from farkle.simulation.workload_planner import (
    TournamentWorkloadPlan,
    WorkloadCapExceeded,
    write_workload_plan,
)
from farkle.utils import parallel
from farkle.utils import random as urandom
from farkle.utils.artifact_contract import (
    ArtifactSidecar,
    retry_transient_io,
    sha256_file,
    sidecar_path,
    write_artifact_with_sidecar_atomic,
)
from farkle.utils.artifacts import write_parquet_atomic
from farkle.utils.authenticated_contract import (
    ArtifactMismatchError,
    canonical_json_bytes,
    capture_source_artifact_unbound,
    pending_publication_recovery,
    producer_code_identity,
    validate_authenticated_artifact_metadata,
)
from farkle.utils.authentication_telemetry import (
    record_authentication_hash,
    record_authentication_open,
)
from farkle.utils.manifest import append_manifest_many, iter_manifest
from farkle.utils.progress import ProgressLogConfig, ScheduledProgressLogger
from farkle.utils.schema_helpers import (
    HOT_DICE_FIELDS,
    OUTCOME_SCHEMA_VERSION,
    TOURNAMENT_METHOD_VERSION,
)
from farkle.utils.streaming_loop import run_streaming_shard
from farkle.utils.telemetry import (
    RecoveryProgress,
    WorkerProgressEndpoint,
    current_supervisor_recorder,
    current_supervisor_scope,
    install_worker_progress_endpoint,
    observe_recovery,
    report_worker_progress,
)
from farkle.utils.writer import atomic_path

# from farkle.utils.logging import setup_info_logging, setup_warning_logging

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration constants (patched by tests/CLI)
# ---------------------------------------------------------------------------
NUM_SHUFFLES: int = 5_907  # Direct low-level API default; runner supplies its resolved plan.

# Counting metrics in pkl file
DESIRED_SEC_PER_CHUNK: int = 10
CKPT_EVERY_SEC: int = 30

# ---------------------------------------------------------------------------
# Dataclass configuration
# ---------------------------------------------------------------------------


@dataclass
class TournamentConfig:
    """Runtime configuration for :func:`run_tournament`."""

    n_players: int = 5
    num_shuffles: int = NUM_SHUFFLES
    desired_sec_per_chunk: int = DESIRED_SEC_PER_CHUNK
    ckpt_every_sec: int = CKPT_EVERY_SEC
    progress_logging: ProgressLogConfig = field(default_factory=ProgressLogConfig)
    n_strategies: int = 5_160  # overridden when strategies are provided
    mp_start_method: str | None = None
    deterministic_batch_size: int = 30
    _direct_roster_sha: str | None = field(default=None, init=False, repr=False)

    @property
    def games_per_shuffle(self) -> int:
        """Number of unique games produced for a full shuffle of strategies."""
        return self.n_strategies // self.n_players


@dataclass(frozen=True, slots=True)
class ShuffleTask:
    """Stable coordinate identity for one complete tournament shuffle."""

    root_seed: int
    k: int
    shuffle_index: int
    shuffle_seed: int
    deterministic_batch_id: int


# metric fields tracked per winning strategy
METRIC_LABELS: Tuple[str, ...] = (
    "winning_score",
    "n_rounds",
    "winner_farkles",
    "winner_rolls",
    "winner_highest_turn",
    "winner_smart_five_uses",
    "winner_n_smart_five_dice",
    "winner_smart_one_uses",
    "winner_n_smart_one_dice",
    *(f"winner_{field}" for field in HOT_DICE_FIELDS),
    "winner_hit_max_rounds",
)


def _extract_winner_metrics(row: Mapping[str, Any], winner: str) -> List[int]:
    """Return the metric vector for the winning player."""

    return [
        row["winning_score"],
        row["n_rounds"],
        row[f"{winner}_farkles"],
        row[f"{winner}_rolls"],
        row[f"{winner}_highest_turn"],
        row[f"{winner}_smart_five_uses"],
        row[f"{winner}_n_smart_five_dice"],
        row[f"{winner}_smart_one_uses"],
        row[f"{winner}_n_smart_one_dice"],
        *(row[f"{winner}_{field}"] for field in HOT_DICE_FIELDS),
        row[f"{winner}_hit_max_rounds"],
    ]


def _require_outcome(row: Mapping[str, Any], *, source: str) -> TerminationStatus:
    """Validate and return one explicit attempted-game outcome."""

    status = row.get("termination_status")
    version = row.get("outcome_schema_version")
    if version != OUTCOME_SCHEMA_VERSION:
        raise RuntimeError(
            f"{source} is not outcome-schema-v{OUTCOME_SCHEMA_VERSION} compatible; "
            "explicit-outcome tournament aggregation is disabled for this row"
        )
    if status not in {member.value for member in TerminationStatus}:
        raise RuntimeError(f"{source} has unsupported termination_status={status!r}")
    outcome = TerminationStatus(status)
    winner_seat = row.get("winner_seat")
    winner_strategy = row.get("winner_strategy")
    if outcome is TerminationStatus.SAFETY_LIMIT:
        if winner_seat is not None or winner_strategy is not None:
            raise RuntimeError(f"{source} fabricates a winner for a safety-limit attempt")
    elif winner_seat is None or winner_strategy is None:
        raise RuntimeError(f"{source} is completed but has no canonical winner")
    return outcome


class OutcomeCounter(Counter[int | str]):
    """Win counter carrying additive attempted/completed exposure conservation."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.attempted_exposures: Counter[int | str] = Counter()
        self.completed_exposures: Counter[int | str] = Counter()
        self.safety_limit_exposures: Counter[int | str] = Counter()
        self.games_attempted = 0
        self.games_completed = 0
        self.games_safety_limit = 0
        super().__init__(*args, **kwargs)

    def record_row(self, row: Mapping[str, Any], *, k: int, source: str) -> TerminationStatus:
        """Record one validated row without fabricating a winner."""

        status = _require_outcome(row, source=source)
        for seat in range(1, k + 1):
            strategy = row.get(f"P{seat}_strategy")
            if strategy is None:
                raise ValueError(f"{source} is missing strategy exposure for P{seat}")
            self.attempted_exposures[strategy] += 1
            if status is TerminationStatus.COMPLETED:
                self.completed_exposures[strategy] += 1
            else:
                self.safety_limit_exposures[strategy] += 1
        self.games_attempted += 1
        if status is TerminationStatus.COMPLETED:
            self.games_completed += 1
        else:
            self.games_safety_limit += 1
        return status

    def absorb(self, other: Counter[int | str]) -> None:
        """Add a worker counter, accepting legacy test doubles as completed games."""

        super().update(other)
        if isinstance(other, OutcomeCounter):
            self.attempted_exposures.update(other.attempted_exposures)
            self.completed_exposures.update(other.completed_exposures)
            self.safety_limit_exposures.update(other.safety_limit_exposures)
            self.games_attempted += other.games_attempted
            self.games_completed += other.games_completed
            self.games_safety_limit += other.games_safety_limit
            return
        completed = int(sum(other.values()))
        self.attempted_exposures.update(other)
        self.completed_exposures.update(other)
        self.games_attempted += completed
        self.games_completed += completed

    def outcome_payload(self) -> dict[str, Any]:
        """Return explicit checkpoint/report counts."""

        return {
            "games_attempted": self.games_attempted,
            "games_completed": self.games_completed,
            "games_safety_limit": self.games_safety_limit,
            "attempted_exposures": dict(self.attempted_exposures),
            "completed_exposures": dict(self.completed_exposures),
            "safety_limit_exposures": dict(self.safety_limit_exposures),
        }

    def __reduce__(self) -> tuple[object, tuple[dict[int | str, int], dict[str, Any]]]:
        """Preserve explicit outcome state across process boundaries."""

        return (_restore_outcome_counter, (dict(self), self.outcome_payload()))


def _restore_outcome_counter(
    counts: dict[int | str, int], outcome_counts: dict[str, Any]
) -> OutcomeCounter:
    """Rebuild a worker result without losing non-Counter conservation fields."""

    restored = OutcomeCounter(counts)
    restored.attempted_exposures.update(outcome_counts.get("attempted_exposures", {}))
    restored.completed_exposures.update(outcome_counts.get("completed_exposures", {}))
    restored.safety_limit_exposures.update(outcome_counts.get("safety_limit_exposures", {}))
    restored.games_attempted = int(outcome_counts.get("games_attempted", 0))
    restored.games_completed = int(outcome_counts.get("games_completed", 0))
    restored.games_safety_limit = int(outcome_counts.get("games_safety_limit", 0))
    return restored


# ---------------------------------------------------------------------------
# Worker state and helpers
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class WorkerState:
    """State container shared between tournament worker processes."""

    strats: list[ThresholdStrategy]
    cfg: TournamentConfig
    game_profile: GameProfile | None = None


_STATE: WorkerState | None = None


def _init_worker(
    strategies: Sequence[ThresholdStrategy],
    config: TournamentConfig,
    game_profile: GameProfile | None = None,
    progress_endpoint: WorkerProgressEndpoint | None = None,
) -> None:
    """Initialize per-process state."""

    global _STATE
    if len(strategies) % config.n_players != 0:
        raise ValueError(f"n_players must divide {len(strategies):,}")
    _STATE = WorkerState(_prepare_public_helper_strategies(strategies), config, game_profile)
    install_worker_progress_endpoint(progress_endpoint)


# ---------------------------------------------------------------------------
# Shuffle-level helpers
# ---------------------------------------------------------------------------


def _coerce_shuffle_task(task: ShuffleTask | int) -> ShuffleTask:
    """Support direct low-level calls while production uses complete coordinates."""

    if isinstance(task, ShuffleTask):
        return task
    state = _STATE
    k = state.cfg.n_players if state is not None else 0
    return ShuffleTask(
        root_seed=int(task),
        k=k,
        shuffle_index=0,
        shuffle_seed=int(task),
        deterministic_batch_id=0,
    )


def _play_one_shuffle(task: ShuffleTask | int, *, collect_rows: bool = False) -> Tuple[
    Counter[int | str],
    Dict[str, Dict[int | str, float]],
    Dict[str, Dict[int | str, float]],
    List[Dict[str, Any]],
]:
    """Play all games for one shuffle and aggregate the results."""

    state = _STATE
    work = _coerce_shuffle_task(task)

    rng = urandom.coordinate_rng(
        urandom.RandomPurpose.SHUFFLE_PERMUTATION,
        root_seed=work.root_seed,
        k=work.k,
        shuffle_index=work.shuffle_index,
    )
    perm = rng.permutation(len(state.strats))  # type: ignore
    game_seeds = [
        urandom.coordinate_seed(
            urandom.RandomPurpose.TOURNAMENT_GAME,
            root_seed=work.root_seed,
            k=work.k,
            shuffle_index=work.shuffle_index,
            game_index=game_index,
            dtype=np.uint32,
        )
        for game_index in range(state.cfg.games_per_shuffle)  # type: ignore[union-attr]
    ]

    wins = OutcomeCounter()
    sums: Dict[str, Dict[int | str, float]] = {m: defaultdict(float) for m in METRIC_LABELS}
    sq_sums: Dict[str, Dict[int | str, float]] = {m: defaultdict(float) for m in METRIC_LABELS}
    rows: List[Dict[str, Any]] = []

    offset = 0
    for game_index, gseed in enumerate(game_seeds):
        idxs = perm[offset : offset + state.cfg.n_players].tolist()  # type: ignore
        offset += state.cfg.n_players  # type: ignore

        game_limits = (
            state.game_profile.tournament_limits(  # type: ignore[union-attr]
                root_seed=work.root_seed,
                k=work.k,
                shuffle_index=work.shuffle_index,
                game_index=game_index,
            )
            if state.game_profile is not None  # type: ignore[union-attr]
            else None
        )
        row = _play_game(  # type: ignore[union-attr]
            int(gseed),
            [state.strats[i] for i in idxs],  # type: ignore[union-attr]
            target_score=(game_limits.target_score if game_limits is not None else 10_000),
            provenance={
                "root_seed": work.root_seed,
                "k": work.k,
                "shuffle_index": work.shuffle_index,
                "game_index": game_index,
                "deterministic_batch_id": work.deterministic_batch_id,
                "shuffle_seed": work.shuffle_seed,
                "game_seed": int(gseed),
                "rng_scheme_version": urandom.RNG_SCHEME_VERSION,
                "rng_purpose_namespace": int(urandom.RandomPurpose.TOURNAMENT_GAME),
            },
            player_rng_coordinates=PlayerRngCoordinates(
                purpose=urandom.RandomPurpose.TOURNAMENT_PLAYER,
                root_seed=work.root_seed,
                k=work.k,
                shuffle_index=work.shuffle_index,
                game_index=game_index,
            ),
            max_rounds=(game_limits.max_rounds if game_limits is not None else 200),
        )
        status = wins.record_row(row, k=work.k, source="Simulation row")
        if status is TerminationStatus.SAFETY_LIMIT:
            if collect_rows:
                rows.append(dict(row))
            continue
        winner = row.get("winner_seat")
        if winner is None:
            raise ValueError("Simulation row missing canonical winner_seat")
        strat_repr = row[f"{winner}_strategy"]
        winner = cast(str, winner)
        metrics = _extract_winner_metrics(row, winner)  # pyright: ignore[reportArgumentType]
        wins[strat_repr] += 1
        for label, value in zip(METRIC_LABELS, metrics, strict=True):
            sums[label][strat_repr] += value
            sq_sums[label][strat_repr] += value * value
        if collect_rows:
            rows.append(dict(row))

    return wins, sums, sq_sums, rows


def _play_shuffle(task: ShuffleTask | int) -> Counter[int | str]:
    """Compatibility wrapper returning only win counts for one shuffle."""

    wins, _, _, _ = _play_one_shuffle(task, collect_rows=False)
    return wins


def _run_chunk(shuffle_tasks: Sequence[ShuffleTask | int]) -> Counter[int | str]:
    """Play a batch of shuffles and tally wins.

    Parameters
    ----------
    shuffle_seed_batch : Sequence[int]
        RNG seeds for each shuffle processed by this worker.

    Returns
    -------
    collections.Counter[str]
        Mapping of strategy strings to win counts for the batch.
    """

    tasks = [_coerce_shuffle_task(task) for task in shuffle_tasks]
    total = OutcomeCounter()
    batch_size = len(tasks)
    if LOGGER.isEnabledFor(logging.DEBUG):
        LOGGER.debug(
            "Processing shuffle batch",
            extra={
                "stage": "simulation",
                "batch_size": batch_size,
                "first_seed": tasks[0].shuffle_seed if batch_size else None,
                "last_seed": tasks[-1].shuffle_seed if batch_size else None,
            },
        )
    for task in tasks:
        try:
            result = _play_shuffle(task)
        except Exception:
            LOGGER.exception(
                "Shuffle failed",
                extra={
                    "stage": "simulation",
                    "shuffle_seed": task.shuffle_seed,
                    "shuffle_index": task.shuffle_index,
                },
            )
            raise
        else:
            total.absorb(result)
            report_worker_progress(
                "simulation_shuffle_complete",
                event_id=f"simulation:{task.root_seed}:{task.k}:{task.shuffle_index}",
                counters={
                    "worker_completed_shuffles": 1,
                    "worker_completed_games": (
                        result.games_attempted
                        if isinstance(result, OutcomeCounter)
                        else int(sum(result.values()))
                    ),
                },
            )
    return total


def _run_chunk_item(
    item: Tuple[int, Sequence[ShuffleTask]],
    *,
    chunk_fn: Callable[..., object],
    record_coverage: bool = False,
) -> Tuple[int, tuple[ShuffleTask, ...], object]:
    chunk_index, seeds = item
    tasks = tuple(seeds)
    if record_coverage:
        records: list[dict[str, Any]] = []
        result = chunk_fn(tasks, shard_records=records)
        return chunk_index, tasks, (result, records)
    return chunk_index, tasks, chunk_fn(tasks)


# Rich metrics variant -------------------------------------------------------


def _run_chunk_metrics(
    shuffle_tasks: Sequence[ShuffleTask | int],
    *,
    collect_rows: bool = False,
    row_dir: Path | None = None,
    manifest_path: Path | None = None,
    row_sidecar: ArtifactSidecar | None = None,
    shard_records: list[dict[str, Any]] | None = None,
) -> Tuple[
    Counter[int | str],
    Dict[str, Dict[int | str, float]],
    Dict[str, Dict[int | str, float]],
]:
    """Play shuffles and accumulate metrics.

    Parameters
    ----------
    shuffle_tasks : Sequence[ShuffleTask]
        Stable coordinate tasks for each shuffle in this process-executor batch.
    collect_rows : bool, default False
        If ``True`` return and optionally persist full per-game rows.
    row_dir : Path | None, default None
        Directory used to write parquet files when ``collect_rows`` is ``True``.
    manifest_path : Path | None, default None
        When provided, append one NDJSON record per shard.

    Returns
    -------
    tuple
        ``(wins, sums, square_sums)`` where each element aggregates the
        respective values over the batch.
    """

    tasks = [_coerce_shuffle_task(task) for task in shuffle_tasks]
    wins_total = OutcomeCounter()
    sums_total: Dict[str, Dict[int | str, float]] = {m: defaultdict(float) for m in METRIC_LABELS}
    sq_total: Dict[str, Dict[int | str, float]] = {m: defaultdict(float) for m in METRIC_LABELS}

    batch_size = len(tasks)
    if LOGGER.isEnabledFor(logging.DEBUG):
        LOGGER.debug(
            "Processing metrics shuffle batch",
            extra={
                "stage": "simulation",
                "batch_size": batch_size,
                "first_seed": tasks[0].shuffle_seed if batch_size else None,
                "last_seed": tasks[-1].shuffle_seed if batch_size else None,
            },
        )
    for task in tasks:
        if (
            row_dir is not None
            and row_sidecar is not None
            and sidecar_path(
                row_dir / f"rows_{task.root_seed}_{task.k}p_{task.shuffle_index:012d}.parquet"
            ).is_file()
        ):
            raise ValueError(
                f"sealed row shard has no scheduled manifest ownership: {task.shuffle_index}"
            )
        wins, sums, sqs, rows = _play_one_shuffle(task, collect_rows=collect_rows)
        wins_total.absorb(wins)
        for label in METRIC_LABELS:
            for k, v in sums[label].items():
                sums_total[label][k] += v
            for k, v in sqs[label].items():
                sq_total[label][k] += v

        if row_dir is not None and collect_rows:
            out = row_dir / f"rows_{task.root_seed}_{task.k}p_{task.shuffle_index:012d}.parquet"
            tbl = simulation_rows_to_table(rows, task.k)
            manifest_file = manifest_path or (row_dir / "manifest.jsonl")
            record = run_streaming_shard(
                out_path=str(out),
                manifest_path=str(manifest_file),
                schema=tbl.schema,
                batch_iter=(tbl,),
                manifest_extra={
                    "path": out.name,
                    "root_seed": task.root_seed,
                    "n_players": task.k,
                    "shuffle_index": task.shuffle_index,
                    "shuffle_seed": task.shuffle_seed,
                    "deterministic_batch_id": task.deterministic_batch_id,
                    "rng_scheme_version": urandom.RNG_SCHEME_VERSION,
                    "rng_purpose_namespace": int(urandom.RandomPurpose.TOURNAMENT_SHUFFLE),
                    "outcome_schema_version": OUTCOME_SCHEMA_VERSION,
                    "tournament_method_version": TOURNAMENT_METHOD_VERSION,
                    "pid": getpid(),
                    **(
                        {"ordered_strategy_roster": _STATE.cfg._direct_roster_sha}
                        if _STATE is not None and _STATE.cfg._direct_roster_sha is not None
                        else {}
                    ),
                    **(
                        {"game_profile_sha256": _STATE.game_profile.sha256}
                        if _STATE is not None and _STATE.game_profile is not None
                        else {}
                    ),
                },
                sidecar=row_sidecar,
            )
            if shard_records is not None and record is not None:
                shard_records.append(record)
            LOGGER.info(
                "Row shard written",
                extra={
                    "stage": "simulation",
                    "shuffle_seed": task.shuffle_seed,
                    "shuffle_index": task.shuffle_index,
                    "rows": len(rows),
                    "path": str(out),
                },
            )

        # free memory for this shuffle
        rows.clear()
        report_worker_progress(
            "simulation_shuffle_complete",
            event_id=f"simulation:{task.root_seed}:{task.k}:{task.shuffle_index}",
            counters={
                "worker_completed_shuffles": 1,
                "worker_completed_games": (
                    wins.games_attempted
                    if isinstance(wins, OutcomeCounter)
                    else int(sum(wins.values()))
                ),
            },
        )

    return wins_total, sums_total, sq_total


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def _measure_throughput(
    sample_strategies: Sequence[ThresholdStrategy],
    sample_games: int = 2_000,
    seed: int = 0,
    game_profile: GameProfile | None = None,
) -> float:
    """Quick benchmark returning games processed per second."""

    seeds = urandom.spawn_seeds(sample_games, seed=seed)
    start = time.perf_counter()
    for game_index, game_seed in enumerate(seeds):
        _play_game(
            int(game_seed),
            sample_strategies,
            target_score=(
                game_profile.default_target_score if game_profile is not None else 10_000
            ),
            max_rounds=(game_profile.default_max_rounds if game_profile is not None else 200),
            player_rng_coordinates=PlayerRngCoordinates(
                purpose=urandom.RandomPurpose.TOURNAMENT_PLAYER,
                root_seed=seed,
                k=len(sample_strategies),
                shuffle_index=0,
                game_index=game_index,
            ),
        )
    return sample_games / (time.perf_counter() - start)


def _save_checkpoint(
    path: Path,
    wins: Counter[int | str],
    sums: Mapping[str, Mapping[int | str, float]] | None,
    sq_sums: Mapping[str, Mapping[int | str, float]] | None,
    *,
    meta: Mapping[str, Any] | None = None,
    sidecar: ArtifactSidecar | None = None,
    temp_dir: Path | None = None,
) -> None:
    """Pickle the current aggregates to path."""

    payload: Dict[str, Any] = {"win_totals": wins}
    if isinstance(wins, OutcomeCounter):
        payload["outcome_counts"] = wins.outcome_payload()
    if sums is not None and sq_sums is not None:
        payload["metric_sums"] = sums
        payload["metric_square_sums"] = sq_sums
    if meta:
        payload["meta"] = dict(meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    if sidecar is None:
        with atomic_path(str(path), temp_dir=temp_dir) as tmp_path:
            Path(tmp_path).write_bytes(content)
        return

    def _write(staged: Path) -> None:
        staged.write_bytes(content)

    write_artifact_with_sidecar_atomic(path, sidecar, _write)


def _read_checkpoint(
    path: Path,
    *,
    cfg: AppConfig | None = None,
    validate_sources: bool = False,
    source_identities: set[str] | None = None,
) -> dict[str, Any]:
    """Decode the same bytes authenticated by the producer sidecar."""
    if cfg is None:
        # The low-level API also supports standalone, local legacy checkpoints.
        return cast(dict[str, Any], pickle.loads(path.read_bytes()))
    metadata = validate_authenticated_artifact_metadata(path, cfg=cfg)
    from farkle.utils.scientific_reuse import compatible_producer

    artifact = metadata.artifact
    if (
        artifact.format_identity is None
        or artifact.format_identity.media_type != "application/x-python-pickle"
        or artifact.logical_operation != "publish_simulation_checkpoint"
        or metadata.stage_identity.stage_key != "simulation"
        or not compatible_producer(metadata.stage_identity, producer_code_identity(cfg))
    ):
        raise ArtifactMismatchError(f"checkpoint producer identity differs: {path}")

    def read() -> bytes:
        record_authentication_open(path)
        with path.open("rb") as handle:
            return handle.read(artifact.byte_length + 1)

    contents = retry_transient_io(read)
    digest = hashlib.sha256(contents).hexdigest()
    record_authentication_hash(path, len(contents))
    if len(contents) != artifact.byte_length or digest != artifact.content_sha256:
        raise ArtifactMismatchError(f"checkpoint bytes do not match its sidecar: {path}")
    foreign = metadata.stage_identity.code != producer_code_identity(cfg)
    if foreign:
        # A rolling aggregate may be replaced after resumption. Its original
        # producer must remain represented by an exact immutable source, or
        # the caller must reconstruct the aggregate from retained shards.
        from farkle.utils.authenticated_contract import load_authenticated_sidecar

        if not any(
            load_authenticated_sidecar(source.artifact.location.path(cfg)).stage_identity.code
            == metadata.stage_identity.code
            for source in metadata.source_artifacts
        ):
            raise ArtifactMismatchError(
                f"Rolling checkpoint lacks retained producer evidence: {path}"
            )
    if validate_sources or foreign:
        expected_paths = {
            cfg.strategy_manifest_root_path().resolve(),
            (path.parent / "simulation_workload_plan.json").resolve(),
        }
        actual_sources = {
            source.artifact.location.path(cfg).resolve(): source
            for source in metadata.source_artifacts
        }
        if (
            set(actual_sources) != expected_paths
            or len(metadata.source_artifacts) != len(expected_paths)
            or metadata.manifest_roots
            or any(
                capture_source_artifact_unbound(source_path, logical_role=source.logical_role)
                != source
                for source_path, source in actual_sources.items()
            )
        ):
            raise ArtifactMismatchError(f"checkpoint strategy or workload identity differs: {path}")
        if source_identities is not None:
            source_identities.update(source.sha256 for source in actual_sources.values())
    payload = pickle.loads(contents)
    if not isinstance(payload, dict):
        raise TypeError(f"checkpoint payload is not a mapping: {path}")
    return payload


_COMPLETE_AGGREGATE_VERSION = 1
_PARTIAL_AGGREGATE_VERSION = 1
_AGGREGATE_REDUCTION = "game_order_then_shuffle_order_then_exact_block_addition"


def _exact_metric_totals(values: Mapping[str, Mapping[int | str, float]]) -> bool:
    """Nonnegative integral partials below 2**53 add exactly in any block order."""
    return all(
        0 <= value < 2**53 and float(value).is_integer()
        for totals in values.values()
        for value in totals.values()
    )


def _coverage_digest(records: list[dict[str, Any]], cfg: TournamentConfig, *, rows: bool) -> str:
    """Bind producer records independently of manifest publication order and telemetry."""
    key = "shuffle_index" if rows else "process_block_index"
    start = 0 if rows else 1
    batch = cfg.deterministic_batch_size
    count = cfg.num_shuffles if rows else (cfg.num_shuffles + batch - 1) // batch
    if len(records) != count or len({record["path"] for record in records}) != count:
        raise ValueError("aggregate coverage inventory is incomplete or has duplicate shards")
    digest = hashlib.sha256()
    for index, record in enumerate(sorted(records, key=lambda item: item[key]), start):
        if (
            record[key] != index
            or (rows and record["rows"] != cfg.games_per_shuffle)
            or (
                not rows
                and record["shuffle_indices"]
                != list(range((index - 1) * batch, min(index * batch, cfg.num_shuffles)))
            )
        ):
            raise ValueError("aggregate coverage coordinates differ from the deterministic plan")
        for key_name in ("data_sha256", "sidecar_sha256", "schema_fingerprint_sha256"):
            value = record[key_name]
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError("aggregate coverage requires sealed shard records")
        digest.update(
            canonical_json_bytes({k: v for k, v in record.items() if k not in {"pid", "ts"}})
        )
        digest.update(b"\n")
    return digest.hexdigest()


def _complete_aggregate_coverage(
    cfg: TournamentConfig,
    *,
    win_totals: OutcomeCounter,
    sums: Mapping[str, Mapping[int | str, float]] | None,
    squares: Mapping[str, Mapping[int | str, float]] | None,
    row_records: list[dict[str, Any]] | None,
    metric_records: list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    """Describe complete coverage only after the producer's full reduction."""
    if (row_records is None and metric_records is None) or not _valid_exact_aggregate(
        cfg, cfg.num_shuffles, win_totals, sums, squares
    ):
        return None
    try:
        return {
            "version": _COMPLETE_AGGREGATE_VERSION,
            "reduction": _AGGREGATE_REDUCTION,
            "row_inventory_sha256": (
                _coverage_digest(row_records, cfg, rows=True) if row_records is not None else None
            ),
            "metric_inventory_sha256": (
                _coverage_digest(metric_records, cfg, rows=False)
                if metric_records is not None
                else None
            ),
        }
    except (KeyError, TypeError, ValueError):
        return None


def _valid_exact_aggregate(
    cfg: TournamentConfig,
    shuffles: int,
    win_totals: OutcomeCounter,
    sums: Mapping[str, Mapping[int | str, float]] | None,
    squares: Mapping[str, Mapping[int | str, float]] | None,
) -> bool:
    if (
        win_totals.games_attempted != shuffles * cfg.games_per_shuffle
        or len(win_totals.attempted_exposures) != cfg.n_strategies
        or any(exposure != shuffles for exposure in win_totals.attempted_exposures.values())
        or sums is None
        or squares is None
        or set(sums) != set(METRIC_LABELS)
        or set(squares) != set(METRIC_LABELS)
        or not _exact_metric_totals(sums)
        or not _exact_metric_totals(squares)
    ):
        return False
    winners = {strategy for strategy, wins in win_totals.items() if wins}
    return not any(
        not winners.issubset(values)
        or any(
            strategy not in win_totals.attempted_exposures
            or (strategy not in winners and value != 0)
            for strategy, value in values.items()
        )
        for aggregate in (sums, squares)
        for values in aggregate.values()
    )


def _restore_complete_aggregate(
    payload: Mapping[str, Any],
    *,
    meta: Mapping[str, Any],
    cfg: TournamentConfig,
    rows_path: Path | None,
    metrics_path: Path | None,
) -> bool:
    """Reconcile the final producer receipt with the current durable evidence."""
    stored_meta = payload.get("meta")
    if not isinstance(stored_meta, Mapping) or any(
        stored_meta.get(key) != value for key, value in meta.items()
    ):
        return False
    receipt = stored_meta.get("complete_aggregate")
    if not isinstance(receipt, dict):
        return False
    if stored_meta.get("completed_shuffle_indices") != list(range(cfg.num_shuffles)):
        return False
    chunks = (cfg.num_shuffles + cfg.deterministic_batch_size - 1) // cfg.deterministic_batch_size
    if stored_meta.get("completed_process_block_indices") != list(range(1, chunks + 1)):
        return False

    discovery = observe_recovery("discovery", "Reconcile complete aggregate coverage")
    try:
        rows = list(iter_manifest(rows_path)) if rows_path is not None else None
        metrics = list(iter_manifest(metrics_path)) if metrics_path is not None else None
        expected = _complete_aggregate_coverage(
            cfg,
            win_totals=_coerce_counter(payload["win_totals"], payload["outcome_counts"]),
            sums=payload["metric_sums"],
            squares=payload["metric_square_sums"],
            row_records=rows,
            metric_records=metrics,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError, AttributeError):
        return False
    if expected is None or receipt != expected:
        return False
    if discovery is not None:
        discovery.advance(coordinates=cfg.num_shuffles)
        discovery.finish()
    # Byte authentication replaces row decoding. A changed shard cannot be
    # consumed by the replay fallback after its sealed bytes fail verification.
    recovery = observe_recovery(
        "authentication",
        "Authenticate shards covered by the complete aggregate",
        total_files=len(rows or ()) + len(metrics or ()),
    )
    for path, records in ((rows_path, rows), (metrics_path, metrics)):
        if path is not None and records is not None:
            for record in records:
                _authenticate_aggregate_shard(path, record)
                if recovery is not None:
                    length = record.get("byte_length")
                    recovery.advance(files=1, byte_count=length if type(length) is int else 0)
    if recovery is not None:
        recovery.finish()
    return True


def _authenticate_aggregate_shard(manifest: Path, record: Mapping[str, Any]) -> None:
    shard = _resolve_manifest_record_path(manifest, record)
    if (
        sha256_file(shard) != record["data_sha256"]
        or sha256_file(sidecar_path(shard)) != record["sidecar_sha256"]
    ):
        raise ValueError(f"aggregate checkpoint shard authentication failed: {shard}")


def _stable_shard_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if key not in {"pid", "ts"}}


def _shard_coordinates(
    records: Iterable[dict[str, Any]], cfg: TournamentConfig, *, rows: bool
) -> set[int]:
    """Validate disjoint, complete reduction units within one inventory."""
    coordinates: set[int] = set()
    paths = set()
    batch_size = cfg.deterministic_batch_size
    for record in records:
        if rows:
            indices = [record["shuffle_index"]]
            if record["rows"] != cfg.games_per_shuffle:
                raise ValueError("row shard does not cover a full shuffle")
        else:
            start = (record["process_block_index"] - 1) * batch_size
            indices = record["shuffle_indices"]
            if not indices or indices != list(
                range(start, min(start + batch_size, cfg.num_shuffles))
            ):
                raise ValueError("metric shard does not cover its full deterministic block")
        if (
            any(type(index) is not int or not 0 <= index < cfg.num_shuffles for index in indices)
            or coordinates.intersection(indices)
            or record["path"] in paths
        ):
            raise ValueError("aggregate shard inventories contain duplicate or invalid coordinates")
        for field_name in ("data_sha256", "sidecar_sha256", "schema_fingerprint_sha256"):
            digest = record[field_name]
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError("aggregate coverage requires sealed shard records")
        coordinates.update(indices)
        paths.add(record["path"])
    return coordinates


def _partial_aggregate_receipt(
    cfg: TournamentConfig,
    *,
    covered: set[int],
    wins: OutcomeCounter,
    sums: Mapping[str, Mapping[int | str, float]] | None,
    squares: Mapping[str, Mapping[int | str, float]] | None,
    rows: list[dict[str, Any]] | None,
    metrics: list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    if (
        not covered
        or (rows is None and metrics is None)
        or not _valid_exact_aggregate(cfg, len(covered), wins, sums, squares)
    ):
        return None
    try:
        for records, row_backed in ((rows, True), (metrics, False)):
            if records is not None and _shard_coordinates(records, cfg, rows=row_backed) != covered:
                return None
    except (KeyError, TypeError, ValueError):
        return None
    return {
        "version": _PARTIAL_AGGREGATE_VERSION,
        "reduction": _AGGREGATE_REDUCTION,
        "shuffle_indices": sorted(covered),
        "rows": None if rows is None else [_stable_shard_record(record) for record in rows],
        "metrics": (
            None if metrics is None else [_stable_shard_record(record) for record in metrics]
        ),
    }


@dataclass
class _RecoveredAggregate:
    wins: OutcomeCounter
    sums: dict[str, dict[int | str, float]]
    squares: dict[str, dict[int | str, float]]
    rows: list[dict[str, Any]] | None
    metrics: list[dict[str, Any]] | None


def _restore_partial_aggregate(
    payload: Mapping[str, Any],
    *,
    meta: Mapping[str, Any],
    cfg: TournamentConfig,
    rows_path: Path | None,
    metrics_path: Path | None,
    temp_dir: Path | None,
) -> _RecoveredAggregate | None:
    """Restore one indivisible aggregate and replay only its durable complement."""
    stored = payload.get("meta", {})
    if not isinstance(stored, Mapping) or any(
        stored.get(key) != value for key, value in meta.items()
    ):
        return None
    receipt = stored.get("partial_aggregate")
    if not isinstance(receipt, dict):
        return None
    discovery = observe_recovery("discovery", "Reconcile partial aggregate coverage")
    try:
        covered = set(receipt["shuffle_indices"])
        wins = _coerce_counter(payload["win_totals"], payload["outcome_counts"])
        sums = _coerce_metric_sums(payload["metric_sums"])
        squares = _coerce_metric_sums(payload["metric_square_sums"])
        expected = _partial_aggregate_receipt(
            cfg,
            covered=covered,
            wins=wins,
            sums=payload["metric_sums"],
            squares=payload["metric_square_sums"],
            rows=receipt["rows"],
            metrics=receipt["metrics"],
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    if expected != receipt or sums is None or squares is None:
        return None
    if (rows_path is None) != (receipt["rows"] is None) or (
        (metrics_path is None) != (receipt["metrics"] is None)
    ):
        return None

    current: dict[str, list[dict[str, Any]]] = {}
    if discovery is not None:
        discovery.advance(coordinates=len(covered))
        discovery.finish()
    remainder: dict[str, list[dict[str, Any]]] = {}
    repairs: list[tuple[Path, list[dict[str, Any]]]] = []
    compatible = True
    recovery = observe_recovery(
        "authentication", "Authenticate shards retained by the partial aggregate"
    )
    for name, path, key in (
        ("rows", rows_path, "shuffle_index"),
        ("metrics", metrics_path, "process_block_index"),
    ):
        if path is None:
            continue
        records = list(iter_manifest(path))
        indexed = {item[key]: item for item in records}
        additions = []
        for saved in receipt[name]:
            existing = indexed.get(saved[key])
            if existing is not None:
                compatible &= _stable_shard_record(existing) == saved
            elif not sidecar_path(path).exists():
                shard = _resolve_manifest_record_path(path, saved)
                if shard.is_file():
                    additions.append(saved)
                else:
                    compatible = False
            else:
                compatible = False
        records.extend(additions)
        # Authenticate every shard kept without decoding its data. The
        # remainder is authenticated during replay.
        _shard_coordinates(records, cfg, rows=name == "rows")
        saved_units = {item[key] for item in receipt[name]}
        for record in records:
            if record[key] in saved_units or (rows_path is not None and name == "metrics"):
                _authenticate_aggregate_shard(path, record)
                if recovery is not None:
                    length = record.get("byte_length")
                    recovery.advance(files=1, byte_count=length if type(length) is int else 0)
        if additions:
            repairs.append((path, additions))
        current[name] = records
        remainder[name] = [item for item in records if item[key] not in saved_units]

    if recovery is not None:
        recovery.finish()

    for path, additions in repairs:
        from farkle.utils.manifest import publication_lock

        with publication_lock(path):
            if sidecar_path(path).exists():
                raise ValueError(f"refusing to repair an immutable simulation manifest: {path}")
            with atomic_path(str(path), temp_dir=temp_dir) as temporary:
                if path.is_file():
                    shutil.copyfile(path, temporary)
                    with Path(temporary).open("ab") as handle:
                        handle.write(b"\n")
                append_manifest_many(temporary, additions, add_timestamp=False)
    if not compatible:
        return None
    if (
        rows_path is not None
        and metrics_path is not None
        and not _shard_coordinates(current["metrics"], cfg, rows=False).issubset(
            _shard_coordinates(current["rows"], cfg, rows=True)
        )
    ):
        raise ValueError("durable metric blocks are missing their required row shards")

    replayed: OutcomeCounter | None
    if rows_path is not None:
        pending = remainder["rows"]
        replayed, extra_sums, extra_squares = _load_row_manifest_aggregates(
            rows_path, records=pending, authenticate=True, temp_dir=temp_dir
        )
        durable = _shard_coordinates(current["rows"], cfg, rows=True)
    else:
        assert metrics_path is not None
        pending = remainder["metrics"]
        if pending:
            replayed, extra_sums, extra_squares = _load_metric_chunk_aggregates(
                metrics_path, records=pending, authenticate=True, temp_dir=temp_dir
            )
        else:
            replayed = OutcomeCounter()
            extra_sums, extra_squares = _empty_metric_aggregates()
        durable = _shard_coordinates(current["metrics"], cfg, rows=False)
    if replayed is None or not (
        _exact_metric_totals(extra_sums) and _exact_metric_totals(extra_squares)
    ):
        return None
    wins.absorb(replayed)
    _reduce_metric_chunk_payloads({0: (extra_sums, extra_squares)}, sums, squares)
    if not _valid_exact_aggregate(cfg, len(durable), wins, sums, squares):
        return None
    if (
        restoration := observe_recovery(
            "restoration",
            "Restore checkpoint aggregate and its durable complement",
            checkpoint_shuffles_restored=len(covered),
            aggregate_shuffles_restored=len(durable),
            total_coordinates=cfg.num_shuffles,
        )
    ) is not None:
        restoration.finish(state="restored")
    LOGGER.info(
        "Restored partial authenticated simulation aggregate",
        extra={
            "stage": "simulation",
            "checkpoint_shuffles": len(covered),
            "additional_durable_shuffles": len(durable - covered),
            "aggregate_rows_replayed": sum(item["rows"] for item in pending),
        },
    )
    return _RecoveredAggregate(wins, sums, squares, current.get("rows"), current.get("metrics"))


def _coerce_counter(raw: object, outcome_counts: Mapping[str, Any] | None = None) -> OutcomeCounter:
    """Coerce checkpointed win totals into a normalized ``Counter``.

    Args:
        raw: Raw win-total payload loaded from checkpoint metadata.

    Returns:
        Counter keyed by normalized strategy identifiers.
    """
    normalized = OutcomeCounter()
    if isinstance(raw, Counter):
        Counter.update(normalized, raw)
    elif isinstance(raw, Mapping):
        Counter.update(
            normalized,
            {int(k) if str(k).isdigit() else k: int(v) for k, v in raw.items()},
        )
    else:
        raise TypeError(f"Unexpected win_totals payload type: {type(raw)}")
    if isinstance(raw, OutcomeCounter) and outcome_counts is None:
        normalized.attempted_exposures.update(raw.attempted_exposures)
        normalized.completed_exposures.update(raw.completed_exposures)
        normalized.safety_limit_exposures.update(raw.safety_limit_exposures)
        normalized.games_attempted = raw.games_attempted
        normalized.games_completed = raw.games_completed
        normalized.games_safety_limit = raw.games_safety_limit
        return normalized
    if outcome_counts is None:
        normalized.attempted_exposures.update(normalized)
        normalized.completed_exposures.update(normalized)
        normalized.games_completed = int(sum(normalized.values()))
        normalized.games_attempted = normalized.games_completed
        return normalized
    for name, target in (
        ("attempted_exposures", normalized.attempted_exposures),
        ("completed_exposures", normalized.completed_exposures),
        ("safety_limit_exposures", normalized.safety_limit_exposures),
    ):
        values = outcome_counts.get(name, {})
        if not isinstance(values, Mapping):
            raise TypeError(f"Unexpected {name} payload type: {type(values)}")
        target.update({int(k) if str(k).isdigit() else k: int(v) for k, v in values.items()})
    normalized.games_attempted = int(outcome_counts.get("games_attempted", 0))
    normalized.games_completed = int(
        outcome_counts.get("games_completed", sum(normalized.values()))
    )
    normalized.games_safety_limit = int(outcome_counts.get("games_safety_limit", 0))
    if min(
        (
            normalized.games_attempted,
            normalized.games_completed,
            normalized.games_safety_limit,
        )
    ) < 0 or any(value < 0 for value in normalized.values()):
        raise ValueError("checkpoint win counts must be nonnegative")
    strategies = (
        set(normalized)
        | set(normalized.attempted_exposures)
        | set(normalized.completed_exposures)
        | set(normalized.safety_limit_exposures)
    )
    for strategy in strategies:
        attempted = normalized.attempted_exposures[strategy]
        completed = normalized.completed_exposures[strategy]
        safety_limit = normalized.safety_limit_exposures[strategy]
        if min(attempted, completed, safety_limit) < 0:
            raise ValueError("checkpoint exposure counts must be nonnegative")
        if attempted != completed + safety_limit or normalized[strategy] > completed:
            raise ValueError("checkpoint strategy exposure conservation failed")
    if normalized.games_attempted != normalized.games_completed + normalized.games_safety_limit:
        raise ValueError("checkpoint outcome counts violate attempted = completed + safety_limit")
    if sum(normalized.values()) != normalized.games_completed:
        raise ValueError("checkpoint wins must equal completed games")
    if normalized.games_attempted:
        attempted_exposures = sum(normalized.attempted_exposures.values())
        if attempted_exposures % normalized.games_attempted:
            raise ValueError("checkpoint attempted exposures do not identify an integer k")
        k = attempted_exposures // normalized.games_attempted
        if k < 2 or sum(normalized.completed_exposures.values()) != k * normalized.games_completed:
            raise ValueError("checkpoint completed exposure conservation failed")
        if sum(normalized.safety_limit_exposures.values()) != k * normalized.games_safety_limit:
            raise ValueError("checkpoint safety-limit exposure conservation failed")
    elif any(
        (
            normalized.games_completed,
            normalized.games_safety_limit,
            sum(normalized.attempted_exposures.values()),
        )
    ):
        raise ValueError("zero attempted games require zero outcome counts")
    return normalized


def _coerce_metric_sums(
    raw: Mapping[str, Mapping[int | str, float]] | None,
) -> Dict[str, Dict[int | str, float]] | None:
    """Coerce checkpointed metric aggregates into normalized nested mappings.

    Args:
        raw: Raw metric aggregate payload loaded from checkpoint metadata.

    Returns:
        Nested default-dict mapping keyed by metric label and strategy identifier.
    """
    if raw is None:
        return None
    return {
        label: defaultdict(
            float,
            {int(k) if str(k).isdigit() else k: float(v) for k, v in raw.get(label, {}).items()},
        )
        for label in METRIC_LABELS
    }


def _empty_metric_aggregates() -> Tuple[
    Dict[str, Dict[int | str, float]],
    Dict[str, Dict[int | str, float]],
]:
    return (
        {label: defaultdict(float) for label in METRIC_LABELS},
        {label: defaultdict(float) for label in METRIC_LABELS},
    )


def _manifest_int_set(manifest_path: Path, key: str) -> set[int]:
    """Collect integer values for one key across manifest records.

    Args:
        manifest_path: Manifest file to scan.
        key: Record key whose integer-like values should be collected.

    Returns:
        Set of successfully parsed integer values.
    """
    values: set[int] = set()
    for record in iter_manifest(manifest_path):
        raw = record.get(key)
        if raw is None:
            continue
        try:
            values.add(int(raw))
        except (TypeError, ValueError):
            continue
    return values


def _resolve_manifest_record_path(manifest_path: Path, record: Mapping[str, Any]) -> Path:
    """Resolve a manifest record's relative or absolute shard path.

    Args:
        manifest_path: Manifest file containing the record.
        record: Manifest record with a ``path`` field.

    Returns:
        Absolute shard path referenced by the record.
    """
    raw_path = record.get("path")
    if raw_path in (None, ""):
        raise ValueError(f"Manifest record missing path at {manifest_path}")
    path = Path(str(raw_path))
    if path.is_absolute():
        return path
    return (manifest_path.parent / path).resolve()


@contextmanager
def _open_aggregate_shard(
    path: Path,
    record: Mapping[str, Any],
    *,
    authenticate: bool,
    temp_dir: Path | None,
    recovery: RecoveryProgress | None = None,
) -> Iterator[pq.ParquetFile]:
    if not authenticate:
        yield pq.ParquetFile(path)
        return
    # Decode the verified bytes even if the live file is replaced afterwards.
    digest = hashlib.sha256()
    size = 0
    if temp_dir is not None:
        temp_dir.mkdir(parents=True, exist_ok=True)
    with SpooledTemporaryFile(
        max_size=1024 * 1024, mode="w+b", dir=str(temp_dir) if temp_dir is not None else None
    ) as verified:
        record_authentication_open(path)
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                size += len(chunk)
                if size > record["byte_length"]:
                    raise ValueError(
                        f"aggregate checkpoint shard grew during authentication: {path}"
                    )
                digest.update(chunk)
                verified.write(chunk)
                if recovery is not None:
                    recovery.advance(byte_count=len(chunk))
        record_authentication_hash(path, size)
        if (
            size != record["byte_length"]
            or digest.hexdigest() != record["data_sha256"]
            or sha256_file(sidecar_path(path)) != record["sidecar_sha256"]
        ):
            raise ValueError(f"aggregate checkpoint shard authentication failed: {path}")
        verified.seek(0)
        yield pq.ParquetFile(verified)


def _load_row_manifest_aggregates(
    manifest_path: Path,
    *,
    records: Iterable[dict[str, Any]] | None = None,
    authenticate: bool = False,
    temp_dir: Path | None = None,
) -> Tuple[
    OutcomeCounter,
    Dict[str, Dict[int | str, float]],
    Dict[str, Dict[int | str, float]],
]:
    """Rebuild win and metric aggregates by replaying row shards from a manifest.

    Args:
        manifest_path: Manifest listing row shard parquet files.

    Returns:
        Tuple of win totals, metric sums, and metric squared sums.
    """
    win_totals = OutcomeCounter()
    metric_sums, metric_sq_sums = _empty_metric_aggregates()
    totals = {"total_files": len(records)} if isinstance(records, Sequence) else {}
    recovery = observe_recovery("reconstruction", f"Replay row shards in {manifest_path}", **totals)

    for record in iter_manifest(manifest_path) if records is None else records:
        row_path = _resolve_manifest_record_path(manifest_path, record)
        if not row_path.exists():
            raise FileNotFoundError(f"Missing row shard listed in manifest: {row_path}")
        with _open_aggregate_shard(
            row_path,
            record,
            authenticate=authenticate,
            temp_dir=temp_dir,
            recovery=recovery,
        ) as parquet_file:
            for batch in parquet_file.iter_batches():
                for row in batch.to_pylist():
                    status = win_totals.record_row(
                        row, k=int(row["k"]), source=f"Row shard {row_path}"
                    )
                    if status is TerminationStatus.SAFETY_LIMIT:
                        continue
                    winner = row.get("winner_seat")
                    if winner is None:
                        raise ValueError(f"Row shard missing canonical winner_seat: {row_path}")
                    winner_name = cast(str, winner)
                    strategy = row.get(f"{winner_name}_strategy")
                    if strategy is None:
                        raise ValueError(
                            f"Row shard missing winner strategy for {winner_name!r}: {row_path}"
                        )
                    metrics = _extract_winner_metrics(row, winner_name)
                    win_totals[strategy] += 1
                    for label, value in zip(METRIC_LABELS, metrics, strict=True):
                        metric_sums[label][strategy] += float(value)
                        metric_sq_sums[label][strategy] += float(value) * float(value)
                if recovery is not None:
                    recovery.advance(rows=batch.num_rows)
        if recovery is not None:
            recovery.advance(files=1, coordinates=1)

    if recovery is not None:
        recovery.finish()
    return win_totals, metric_sums, metric_sq_sums


def _load_metric_chunk_aggregates(
    manifest_path: Path,
    *,
    records: Iterable[dict[str, Any]] | None = None,
    authenticate: bool = False,
    temp_dir: Path | None = None,
) -> Tuple[
    OutcomeCounter | None,
    Dict[str, Dict[int | str, float]],
    Dict[str, Dict[int | str, float]],
]:
    """Rebuild aggregates from metric chunk shards listed in a manifest.

    Args:
        manifest_path: Manifest listing metric chunk parquet files.

    Returns:
        Tuple of optional win totals, metric sums, and metric squared sums.
    """
    win_totals = OutcomeCounter()
    metric_sums, metric_sq_sums = _empty_metric_aggregates()
    wins_available = True
    outcomes_available = True
    totals = {"total_files": len(records)} if isinstance(records, Sequence) else {}
    recovery = observe_recovery(
        "reconstruction", f"Replay metric blocks in {manifest_path}", **totals
    )

    for record in iter_manifest(manifest_path) if records is None else records:
        chunk_path = _resolve_manifest_record_path(manifest_path, record)
        if not chunk_path.exists():
            raise FileNotFoundError(f"Missing metric chunk listed in manifest: {chunk_path}")
        with _open_aggregate_shard(
            chunk_path,
            record,
            authenticate=authenticate,
            temp_dir=temp_dir,
            recovery=recovery,
        ) as parquet_file:
            column_names = set(parquet_file.schema_arrow.names)
            file_has_wins = "wins" in column_names
            wins_available = wins_available and file_has_wins
            columns = ["metric", "strategy", "sum", "square_sum"]
            if file_has_wins:
                columns.append("wins")
            outcome_columns = [
                "attempted_exposures",
                "completed_exposures",
                "safety_limit_exposures",
            ]
            file_has_outcomes = set(outcome_columns).issubset(column_names)
            outcomes_available = outcomes_available and file_has_outcomes
            if file_has_outcomes:
                columns.extend(outcome_columns)
            for batch in parquet_file.iter_batches(columns=columns):
                for row in batch.to_pylist():
                    label = row["metric"]
                    strategy = row["strategy"]
                    metric_sums[label][strategy] += float(row["sum"])
                    metric_sq_sums[label][strategy] += float(row["square_sum"])
                    if wins_available and file_has_wins and label == METRIC_LABELS[0]:
                        win_totals[strategy] += int(row["wins"])
                        if file_has_outcomes:
                            win_totals.attempted_exposures[strategy] += int(
                                row["attempted_exposures"]
                            )
                            win_totals.completed_exposures[strategy] += int(
                                row["completed_exposures"]
                            )
                            win_totals.safety_limit_exposures[strategy] += int(
                                row["safety_limit_exposures"]
                            )
                        else:
                            wins = int(row["wins"])
                            win_totals.attempted_exposures[strategy] += wins
                            win_totals.completed_exposures[strategy] += wins
                if recovery is not None:
                    recovery.advance(rows=batch.num_rows)
        if recovery is not None:
            recovery.advance(files=1)

    if recovery is not None:
        recovery.finish()

    if wins_available:
        win_totals.games_completed = int(sum(win_totals.values()))
        win_totals.games_attempted = int(sum(win_totals.attempted_exposures.values()))
        if outcomes_available and win_totals.games_attempted:
            # Every game contributes exactly k exposures; manifests own one k.
            player_counts = _manifest_int_set(manifest_path, "n_players")
            if len(player_counts) != 1:
                raise ValueError(f"Metric manifest must identify one player count: {player_counts}")
            k = next(iter(player_counts))
            win_totals.games_attempted //= k
            win_totals.games_safety_limit = (
                int(sum(win_totals.safety_limit_exposures.values())) // k
            )
        elif not outcomes_available:
            win_totals.games_attempted = win_totals.games_completed

    return (win_totals if wins_available else None), metric_sums, metric_sq_sums


def _iter_original_chunk_items(
    *,
    num_shuffles: int,
    shuffles_per_chunk: int,
    global_seed: int,
    k: int = 0,
    deterministic_batch_size: int = 30,
) -> Iterator[Tuple[int, List[ShuffleTask]]]:
    """Yield deterministic shuffle-seed chunks in original chunk order.

    Args:
        num_shuffles: Total number of shuffle seeds to generate.
        shuffles_per_chunk: Maximum seeds per emitted chunk.
        global_seed: Root seed used to spawn deterministic chunk seeds.

    Yields:
        ``(chunk_index, chunk_seeds)`` pairs in original execution order.
    """
    task_iter = iter(
        ShuffleTask(
            root_seed=global_seed,
            k=k,
            shuffle_index=shuffle_index,
            shuffle_seed=urandom.coordinate_seed(
                urandom.RandomPurpose.TOURNAMENT_SHUFFLE,
                root_seed=global_seed,
                k=k,
                shuffle_index=shuffle_index,
                dtype=np.uint32,
            ),
            deterministic_batch_id=shuffle_index // deterministic_batch_size,
        )
        for shuffle_index in range(num_shuffles)
    )
    chunk_index = 0
    while True:
        chunk = list(islice(task_iter, shuffles_per_chunk))
        if not chunk:
            return
        chunk_index += 1
        yield chunk_index, chunk


def _iter_pending_chunk_items(
    *,
    num_shuffles: int,
    shuffles_per_chunk: int,
    global_seed: int,
    k: int = 0,
    deterministic_batch_size: int = 30,
    completed_shuffle_indices: set[int],
    completed_chunk_indices: set[int],
) -> Iterator[Tuple[int, List[ShuffleTask]]]:
    """Yield only the unfinished shuffle chunks needed for a resumed run.

    Args:
        num_shuffles: Total number of shuffle seeds to generate.
        shuffles_per_chunk: Maximum seeds per emitted chunk.
        global_seed: Root seed used to spawn deterministic chunk seeds.
        completed_shuffle_indices: Semantic shuffle indices already processed in prior runs.
        completed_chunk_indices: Chunk indices already fully processed.

    Yields:
        ``(chunk_index, pending_seeds)`` pairs for remaining work only.
    """
    for chunk_index, chunk in _iter_original_chunk_items(
        num_shuffles=num_shuffles,
        shuffles_per_chunk=shuffles_per_chunk,
        global_seed=global_seed,
        k=k,
        deterministic_batch_size=deterministic_batch_size,
    ):
        if chunk_index in completed_chunk_indices:
            continue
        pending = [task for task in chunk if task.shuffle_index not in completed_shuffle_indices]
        if pending:
            yield chunk_index, pending


def _reduce_metric_chunk_payloads(
    collected_chunks: Mapping[
        int,
        Tuple[
            Dict[str, Dict[int | str, float]],
            Dict[str, Dict[int | str, float]],
        ],
    ],
    metric_sums: Dict[str, Dict[int | str, float]],
    metric_sq_sums: Dict[str, Dict[int | str, float]],
) -> None:
    """Reduce chunk-level metric payloads in deterministic chunk order."""

    for chunk_index in sorted(collected_chunks):
        sums, sqs = collected_chunks[chunk_index]
        for label in METRIC_LABELS:
            for strategy, value in sums[label].items():
                metric_sums[label][strategy] += value
            for strategy, value in sqs[label].items():
                metric_sq_sums[label][strategy] += value


def _publish_metric_block(
    directory: Path,
    *,
    chunk_index: int,
    block_tasks: Sequence[ShuffleTask],
    global_seed: int,
    wins: Counter[int | str],
    sums: dict[str, dict[int | str, float]],
    sqs: dict[str, dict[int | str, float]],
    sidecar: ArtifactSidecar | None,
    oracle_game_profile: GameProfile | None,
    direct_roster_sha: str | None = None,
) -> dict[str, Any] | None:
    """Publish the metric shard for one deterministic process block."""
    chunk_path = directory / f"metrics_{chunk_index:06d}.parquet"
    if sidecar is not None and sidecar_path(chunk_path).is_file():
        raise ValueError(f"sealed metric shard has no scheduled manifest ownership: {chunk_path}")
    rows = [
        {
            "metric": label,
            "strategy": strat,
            "sum": val,
            "square_sum": sqs[label][strat],
            "wins": int(wins.get(strat, 0)),
        }
        for label in METRIC_LABELS
        for strat in sorted(
            set(sums[label])
            | set(wins.attempted_exposures if isinstance(wins, OutcomeCounter) else wins),
            key=str,
        )
        for val in [sums[label].get(strat, 0.0)]
    ]
    for row in rows:
        strategy = cast(int | str, row["strategy"])
        row["attempted_exposures"] = int(
            wins.attempted_exposures.get(strategy, 0)
            if isinstance(wins, OutcomeCounter)
            else wins.get(strategy, 0)
        )
        row["completed_exposures"] = int(
            wins.completed_exposures.get(strategy, 0)
            if isinstance(wins, OutcomeCounter)
            else wins.get(strategy, 0)
        )
        row["safety_limit_exposures"] = int(
            wins.safety_limit_exposures.get(strategy, 0) if isinstance(wins, OutcomeCounter) else 0
        )
    tbl = pa.Table.from_pylist(rows)
    manifest_file = directory / "metrics_manifest.jsonl"
    return run_streaming_shard(
        out_path=str(chunk_path),
        manifest_path=str(manifest_file),
        schema=tbl.schema,
        batch_iter=(tbl,),
        manifest_extra={
            "path": chunk_path.name,
            "chunk_index": chunk_index,
            **({"ordered_strategy_roster": direct_roster_sha} if direct_roster_sha else {}),
            "process_block_index": chunk_index,
            "root_seed": global_seed,
            "n_players": block_tasks[0].k,
            "deterministic_batch_id": block_tasks[0].deterministic_batch_id,
            "shuffle_index_start": block_tasks[0].shuffle_index,
            "shuffle_index_end": block_tasks[-1].shuffle_index,
            "shuffle_count": len(block_tasks),
            "shuffle_indices": [task.shuffle_index for task in block_tasks],
            "shuffle_seeds": [task.shuffle_seed for task in block_tasks],
            "rng_scheme_version": urandom.RNG_SCHEME_VERSION,
            "rng_purpose_namespace": int(urandom.RandomPurpose.TOURNAMENT_SHUFFLE),
            "outcome_schema_version": OUTCOME_SCHEMA_VERSION,
            "tournament_method_version": TOURNAMENT_METHOD_VERSION,
            **(
                {"game_profile_sha256": oracle_game_profile.sha256}
                if oracle_game_profile is not None
                else {}
            ),
        },
        sidecar=sidecar,
    )


def _rebuild_metric_block(
    cfg: TournamentConfig,
    *,
    global_seed: int,
    chunk_index: int,
    rows_path: Path,
    row_records: list[dict[str, Any]],
    metric_dir: Path,
    sidecar: ArtifactSidecar,
    oracle_game_profile: GameProfile | None,
) -> dict[str, Any] | None:
    """Reconstruct one missing metric shard in the original shuffle grouping."""
    start = (chunk_index - 1) * cfg.deterministic_batch_size
    expected = set(range(start, min(start + cfg.deterministic_batch_size, cfg.num_shuffles)))
    if _shard_coordinates(row_records, cfg, rows=True) != expected:
        raise ValueError(f"cannot reconstruct incomplete metric block {chunk_index}")
    wins = OutcomeCounter()
    sums, squares = _empty_metric_aggregates()
    tasks = []
    for record in sorted(row_records, key=lambda item: item["shuffle_index"]):
        shuffle_wins, shuffle_sums, shuffle_squares = _load_row_manifest_aggregates(
            rows_path,
            records=(record,),
            authenticate=True,
            temp_dir=sidecar._cfg.io.temp_dir if sidecar._cfg is not None else None,
        )
        wins.absorb(shuffle_wins)
        _reduce_metric_chunk_payloads({0: (shuffle_sums, shuffle_squares)}, sums, squares)
        tasks.append(
            ShuffleTask(
                root_seed=global_seed,
                k=cfg.n_players,
                shuffle_index=record["shuffle_index"],
                shuffle_seed=record["shuffle_seed"],
                deterministic_batch_id=chunk_index - 1,
            )
        )
    return _publish_metric_block(
        metric_dir,
        chunk_index=chunk_index,
        block_tasks=tasks,
        global_seed=global_seed,
        wins=wins,
        sums=sums,
        sqs=squares,
        sidecar=sidecar,
        oracle_game_profile=oracle_game_profile,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_tournament(
    *,
    config: TournamentConfig | None = None,
    global_seed: int = 0,
    checkpoint_path: Path | str = "checkpoint.pkl",
    n_jobs: int | None = None,
    max_in_flight_per_worker: int = 4,
    collect_metrics: bool = False,
    row_output_directory: Path | None = None,  # None if --row-dir omitted
    metric_chunk_directory: Path | None = None,
    num_shuffles: int | None = None,
    strategies: Sequence[ThresholdStrategy] | None = None,
    resume: bool = True,
    checkpoint_metadata: Mapping[str, Any] | None = None,
    workload_plan: TournamentWorkloadPlan | None = None,
    workload_plan_path: Path | None = None,
    oracle_game_profile: GameProfile | None = None,
    memory_guard: parallel.ProcessTreeMemoryGuard | None = None,
    row_sidecar: ArtifactSidecar | None = None,
    metric_chunk_sidecar: ArtifactSidecar | None = None,
    checkpoint_sidecar: ArtifactSidecar | None = None,
    checkpoint_loader: Callable[[], dict[str, Any] | None] | None = None,
    write_final_metrics_artifact: bool = True,
    write_workload_plan_artifact: bool = True,
    execution_policy: Mapping[str, object] | None = None,
    temp_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Run a multi-process Monte-Carlo Farkle tournament.

    Parameters
    ----------
    config : TournamentConfig, optional
        Encapsulates all tunable constants (number of players, shuffle count,
        checkpoint cadence, etc.). If ``None`` a default instance is created
        from the module-level constants.
    global_seed : int, default 0
        Seed for the master RNG that generates per-shuffle seeds -- make this
        different to obtain a fresh tournament.
    checkpoint_path : str | pathlib.Path, default "checkpoint.pkl"
        Location for periodic checkpoint pickles. Parent directories are
        created automatically.
    n_jobs : int | None, default None
        Worker processes to spawn after normalization via
        :func:`farkle.utils.parallel.normalize_n_jobs`: ``None`` uses ``1``,
        ``0`` uses ``os.cpu_count()``, and positive values are used directly.
    max_in_flight_per_worker : int, default 4
        Maximum outstanding futures per resolved process worker. AppConfig-driven
        runs supply the configured resource multiplier.
    collect_metrics : bool, default False
        If ``True``, per-strategy means/variances for several game metrics are
        accumulated in addition to raw win counts.
    row_output_directory : pathlib.Path | None, default None
        When supplied, every worker writes complete per-game rows to this
        directory as Parquet files (requires *pyarrow*).
    metric_chunk_directory : pathlib.Path | None, default None
        Persist per-chunk metric aggregates to this directory instead of
        keeping them all in memory.
    num_shuffles : int | None, default None
        Explicit shuffle count. When omitted, use the supplied configuration's
        count or the default TournamentConfig count.
    resume : bool, default True
        When ``True`` (default), resume from existing checkpoints and manifests
        to avoid recomputing completed work.
    checkpoint_metadata : Mapping[str, Any] | None, default None
        Optional metadata to store alongside checkpoints for resume validation.
    strategies : Sequence[ThresholdStrategy] | None, default None
        Ordered strategy grid. Canonical integer IDs are preserved; missing
        IDs receive deterministic helper-local integers by input position
        before throughput measurement or worker dispatch.

    Notes
    -----
    Workload settings are resolved into a separate TournamentConfig for each call.

    Side Effects
    ------------
    Creates/updates ``checkpoint_path`` and, if ``row_output_directory`` is
    given, a set of Parquet files containing raw game rows. When
    ``metric_chunk_directory`` is set, per-chunk metric aggregates are also
    written there.
    """
    ckpt_path = Path(checkpoint_path)
    unsealed_run_checkpoint = (
        checkpoint_sidecar is None
        and ckpt_path.name.endswith("p_checkpoint.pkl")
        and ckpt_path.is_file()
        and not sidecar_path(ckpt_path).exists()
        and sidecar_path(ckpt_path.with_name("simulation_workload_plan.json")).is_file()
    )
    if pending_publication_recovery(ckpt_path) or unsealed_run_checkpoint:
        # The standalone API cannot establish run ownership from a checkpoint path.
        raise ArtifactMismatchError(
            f"Interrupted authenticated checkpoint at {checkpoint_path}. "
            "Restart with the run command and the owning configuration."
        )
    if max_in_flight_per_worker < 1:
        raise ValueError("max_in_flight_per_worker must be positive")
    if strategies is None:
        strategies, _ = generate_strategy_grid()
    strategies = _prepare_public_helper_strategies(strategies)

    supplied = config if config is not None else TournamentConfig()
    cfg = replace(
        supplied,
        num_shuffles=supplied.num_shuffles if num_shuffles is None else num_shuffles,
        n_strategies=len(strategies),
    )
    if cfg.n_players < 2:
        raise ValueError("n_players must be ≥2")
    if cfg.n_strategies % cfg.n_players != 0:
        raise ValueError(f"n_players must divide {cfg.n_strategies:,}")
    if cfg.deterministic_batch_size < 1:
        raise ValueError("deterministic_batch_size must be positive")

    checkpoint_meta = {
        "n_players": cfg.n_players,
        "num_shuffles": cfg.num_shuffles,
        "global_seed": global_seed,
        "n_strategies": cfg.n_strategies,
        "rng_scheme_version": urandom.RNG_SCHEME_VERSION,
        "outcome_schema_version": OUTCOME_SCHEMA_VERSION,
        "tournament_method_version": TOURNAMENT_METHOD_VERSION,
        "rng_bit_generator": "PCG64DXSM",
        "coordinate_contract_version": 2,
        "shuffle_purpose_namespace": int(urandom.RandomPurpose.TOURNAMENT_SHUFFLE),
        "shuffle_permutation_purpose_namespace": int(urandom.RandomPurpose.SHUFFLE_PERMUTATION),
        "game_purpose_namespace": int(urandom.RandomPurpose.TOURNAMENT_GAME),
        "player_purpose_namespace": int(urandom.RandomPurpose.TOURNAMENT_PLAYER),
        "deterministic_batch_size": cfg.deterministic_batch_size,
    }
    if oracle_game_profile is not None:
        checkpoint_meta["game_profile_sha256"] = oracle_game_profile.sha256
    if checkpoint_metadata:
        checkpoint_meta.update(checkpoint_metadata)
    direct_checkpoint = None
    if checkpoint_loader is None:
        cfg._direct_roster_sha = ordered_roster_digest(
            strategies, build_strategy_manifest(strategies)
        )
        checkpoint_meta["ordered_strategy_roster"] = cfg._direct_roster_sha
        checkpoint_meta["tournament_method_version"] = TOURNAMENT_METHOD_VERSION
        if ckpt_path.exists():
            direct_checkpoint = _read_checkpoint(
                ckpt_path, cfg=checkpoint_sidecar._cfg if checkpoint_sidecar else None
            )
            stored = (
                direct_checkpoint.get("meta", {}) if isinstance(direct_checkpoint, Mapping) else {}
            )
            if (
                not isinstance(stored, Mapping)
                or stored.get("ordered_strategy_roster") != cfg._direct_roster_sha
            ):
                if (
                    isinstance(stored, Mapping)
                    and stored.get("rng_scheme_version", urandom.RNG_SCHEME_VERSION)
                    != urandom.RNG_SCHEME_VERSION
                ):
                    raise ValueError(
                        "Checkpoint RNG scheme is stale or unsupported; restart from a v2 output root"
                    )
                raise ValueError(f"Checkpoint strategy roster differs or is missing at {ckpt_path}")
            if stored.get("tournament_method_version") != TOURNAMENT_METHOD_VERSION:
                raise ValueError(
                    f"Incompatible tournament method at {ckpt_path}; use a new output path"
                )
        for directory, name in (
            (row_output_directory, "manifest.jsonl"),
            (metric_chunk_directory, "metrics_manifest.jsonl"),
        ):
            if directory is None:
                continue
            path = directory / name
            for record in iter_manifest(path):
                if record.get("ordered_strategy_roster") != cfg._direct_roster_sha:
                    raise ValueError(f"Shard strategy roster differs or is missing at {path}")
                if record.get("tournament_method_version") != TOURNAMENT_METHOD_VERSION:
                    raise ValueError(
                        f"Incompatible tournament method at {path}; use a new output path"
                    )
    # Generate coverage receipts from the producer's reduced state.
    checkpoint_meta.pop("complete_aggregate", None)
    checkpoint_meta.pop("partial_aggregate", None)
    if workload_plan is not None:
        checkpoint_meta.update(
            {
                "workload_plan_version": workload_plan.plan_version,
                "screening_resolution_delta": workload_plan.resolution_delta,
                "screening_interval_confidence": workload_plan.confidence,
                "batch_count": workload_plan.batch_count,
                "shuffles_per_batch": workload_plan.shuffles_per_batch,
                "batch_construction": workload_plan.batch_construction,
            }
        )

    recorder = current_supervisor_recorder()
    scope = current_supervisor_scope()
    policy_metadata = dict(execution_policy or {})
    if scope is not None:
        scope.update(
            phase="simulation_preflight",
            state="preparing",
            progress={
                "root_seed": global_seed,
                "current_player_count": cfg.n_players,
                "planned_shuffles": cfg.num_shuffles,
                "planned_games": cfg.num_shuffles * cfg.games_per_shuffle,
                # The root scope spans successive k tournaments, but each worker
                # channel reports counts only for its own tournament execution.
                "worker_completed_games": 0,
                "worker_completed_shuffles": 0,
                "completed_games": 0,
                "completed_shuffles": 0,
                "recovery": None,
                "reused_attempted_games": 0,
                "newly_simulated_games": 0,
                **policy_metadata,
            },
        )

    # Production v3 publication already owns a resolved workload plan before
    # entering this function.  The historical 2,000-game serial calibration was
    # only an operational projection, but it delayed the first executor submission
    # by minutes on pathological sample matchups.  Retain it solely for the
    # legacy direct API that explicitly asks this function to publish a plan.
    games_per_sec: float | None = None
    if workload_plan is not None and write_workload_plan_artifact:
        if oracle_game_profile is None:
            games_per_sec = _measure_throughput(strategies[: cfg.n_players])
        else:
            games_per_sec = _measure_throughput(
                strategies[: cfg.n_players],
                game_profile=oracle_game_profile,
            )
    if workload_plan is not None:
        if (
            workload_plan.k != cfg.n_players
            or workload_plan.strategy_count != cfg.n_strategies
            or workload_plan.required_shuffles != cfg.num_shuffles
            or workload_plan.shuffles_per_batch != cfg.deterministic_batch_size
        ):
            raise ValueError(
                "Tournament workload plan does not match the resolved run configuration"
            )
        if games_per_sec is not None:
            workload_plan = workload_plan.with_games_per_second(games_per_sec)
        if workload_plan_path is not None and write_workload_plan_artifact:
            write_workload_plan(workload_plan_path, workload_plan, temp_dir=temp_dir)
        LOGGER.info(
            "Tournament workload projection complete",
            extra={"stage": "simulation", **workload_plan.to_dict()},
        )
        if workload_plan.cap_exceeded:
            raise WorkloadCapExceeded(workload_plan)
    shuffles_per_chunk = cfg.deterministic_batch_size
    LOGGER.debug(
        "Resolved immutable process-block sizing",
        extra={
            "stage": "simulation",
            "n_players": cfg.n_players,
            "games_per_shuffle": cfg.games_per_shuffle,
            "shuffles_per_process_block": shuffles_per_chunk,
            "projected_games_per_second": games_per_sec,
            "serial_calibration_performed": games_per_sec is not None,
        },
    )

    win_totals = OutcomeCounter()
    games_completed = 0
    metric_sums: Dict[str, Dict[int | str, float]] | None
    metric_sq_sums: Dict[str, Dict[int | str, float]] | None

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    last_ckpt = time.perf_counter()
    payload = (
        (checkpoint_loader() if checkpoint_loader is not None else direct_checkpoint)
        if resume
        else None
    )
    if payload is not None:
        persisted_meta = payload.get("meta", {}) if isinstance(payload, Mapping) else {}
        if (
            isinstance(persisted_meta, Mapping)
            and "rng_scheme_version" in persisted_meta
            and persisted_meta.get("rng_scheme_version") != urandom.RNG_SCHEME_VERSION
        ):
            raise ValueError(
                "Checkpoint RNG scheme is stale or unsupported; restart from a v2 output root"
            )
        if (
            isinstance(persisted_meta, Mapping)
            and "num_shuffles" in persisted_meta
            and persisted_meta["num_shuffles"] != cfg.num_shuffles
        ):
            raise ValueError(
                f"Checkpoint shuffle count differs at {ckpt_path}. It records "
                f"{persisted_meta['num_shuffles']!r} shuffles and the resolved workload "
                f"requires {cfg.num_shuffles}. Resume with the original count or use a new output path."
            )
        raw_counts = payload.get("win_totals", payload)
        outcome_counts = payload.get("outcome_counts")
        win_totals = _coerce_counter(
            raw_counts, outcome_counts if isinstance(outcome_counts, Mapping) else None
        )
        games_completed = win_totals.games_completed
    # Authenticated row/metric manifests are durable recovery authorities in
    # their own right.  Requiring a periodic aggregate checkpoint here caused
    # already published shuffles to be replayed after interruption.
    can_resume_from_artifacts = resume

    collect_rows = row_output_directory is not None
    if collect_rows:
        assert row_output_directory is not None
        row_output_directory.mkdir(parents=True, exist_ok=True)
    row_manifest_path = (row_output_directory / "manifest.jsonl") if row_output_directory else None

    metrics_manifest_path: Path | None = None
    if metric_chunk_directory is not None:
        metric_chunk_directory.mkdir(parents=True, exist_ok=True)
        metrics_manifest_path = metric_chunk_directory / "metrics_manifest.jsonl"

    if (
        checkpoint_loader is not None
        and payload is not None
        and _restore_complete_aggregate(
            payload,
            meta=checkpoint_meta,
            cfg=cfg,
            rows_path=row_manifest_path,
            metrics_path=metrics_manifest_path,
        )
    ):
        if (
            restoration := observe_recovery(
                "restoration",
                "Restore complete authenticated aggregate",
                aggregate_shuffles_restored=cfg.num_shuffles,
                total_coordinates=cfg.num_shuffles,
            )
        ) is not None:
            restoration.finish(state="restored")
        if recorder is not None and scope is not None:
            recorder.record_completion_summary(
                f"{scope.scope}:simulation:k={cfg.n_players}",
                stage="simulation",
                summary={
                    "root_seed": global_seed,
                    "player_count": cfg.n_players,
                    "reused_attempted_games": cfg.num_shuffles * cfg.games_per_shuffle,
                    "reused_shuffles": cfg.num_shuffles,
                    "newly_simulated_games": 0,
                    "aggregate_rows_replayed": 0,
                    "recovery_phases": scope.recovery_summary(),
                },
            )
        LOGGER.info(
            "Restored complete authenticated simulation aggregate",
            extra={
                "stage": "simulation",
                "checkpoint_path": str(ckpt_path),
                "covered_shuffles": cfg.num_shuffles,
                "aggregate_rows_replayed": 0,
                "new_games_simulated": 0,
            },
        )
        return payload

    recovered = (
        _restore_partial_aggregate(
            payload,
            meta=checkpoint_meta,
            cfg=cfg,
            rows_path=row_manifest_path,
            metrics_path=metrics_manifest_path,
            temp_dir=temp_dir,
        )
        if checkpoint_loader is not None and payload is not None
        else None
    )
    recover_from_shards = checkpoint_loader is not None and (
        (row_manifest_path is not None and row_manifest_path.is_file())
        or (metrics_manifest_path is not None and metrics_manifest_path.is_file())
    )
    if (collect_metrics or collect_rows) and not recover_from_shards:
        metric_sums = _coerce_metric_sums(payload.get("metric_sums") if payload else None)
        metric_sq_sums = _coerce_metric_sums(payload.get("metric_square_sums") if payload else None)
        if metric_sq_sums is None and payload:
            metric_sq_sums = _coerce_metric_sums(payload.get("metric_sq_sums"))
    else:
        metric_sums = None
        metric_sq_sums = None

    checkpoint_payload_meta = payload.get("meta", {}) if isinstance(payload, Mapping) else {}
    if not isinstance(checkpoint_payload_meta, Mapping):
        checkpoint_payload_meta = {}
    authenticate_replay = False
    if (
        checkpoint_loader is not None
        and (
            "complete_aggregate" in checkpoint_payload_meta
            or "partial_aggregate" in checkpoint_payload_meta
        )
        and (row_manifest_path is not None or metrics_manifest_path is not None)
    ):
        # An aggregate outside the complete fast path cannot grant ownership
        # of coordinates that are absent from the durable manifests.
        if recovered is None and "partial_aggregate" in checkpoint_payload_meta:
            authenticate_replay = True
        checkpoint_payload_meta = {}
        if recovered is None:
            win_totals = OutcomeCounter()
            games_completed = 0
            metric_sums = metric_sq_sums = None
    completed_shuffle_indices = {
        int(value) for value in checkpoint_payload_meta.get("completed_shuffle_indices", [])
    }
    if can_resume_from_artifacts and row_manifest_path is not None and row_manifest_path.exists():
        completed_shuffle_indices |= _manifest_int_set(row_manifest_path, "shuffle_index")
        if completed_shuffle_indices:
            LOGGER.info(
                "Recovered completed semantic shuffle coordinates from row manifest",
                extra={
                    "stage": "simulation",
                    "completed_shuffles": len(completed_shuffle_indices),
                    "remaining_shuffles": max(0, cfg.num_shuffles - len(completed_shuffle_indices)),
                    "manifest_path": str(row_manifest_path),
                },
            )

    completed_chunk_indices = {
        int(value) for value in checkpoint_payload_meta.get("completed_process_block_indices", [])
    }
    if (
        can_resume_from_artifacts
        and metrics_manifest_path is not None
        and metrics_manifest_path.exists()
    ):
        completed_chunk_indices |= _manifest_int_set(metrics_manifest_path, "process_block_index")
        completed_chunk_indices |= _manifest_int_set(metrics_manifest_path, "chunk_index")
        if recovered is not None and row_manifest_path is None:
            completed_shuffle_indices |= _shard_coordinates(
                recovered.metrics or (), cfg, rows=False
            )
        if completed_chunk_indices:
            total_chunks = (cfg.num_shuffles + shuffles_per_chunk - 1) // shuffles_per_chunk
            LOGGER.info(
                "Recovered completed metric chunks from manifest",
                extra={
                    "stage": "simulation",
                    "completed_chunks": len(completed_chunk_indices),
                    "remaining_chunks": max(0, total_chunks - len(completed_chunk_indices)),
                    "manifest_path": str(metrics_manifest_path),
                },
            )

    checkpoint_meta["completed_shuffle_indices"] = sorted(completed_shuffle_indices)
    checkpoint_meta["completed_process_block_indices"] = sorted(completed_chunk_indices)

    recovered_metric_state = False
    if recovered is not None:
        win_totals, metric_sums, metric_sq_sums = recovered.wins, recovered.sums, recovered.squares
        games_completed = win_totals.games_completed
        recovered_metric_state = True
    elif can_resume_from_artifacts and row_manifest_path is not None and row_manifest_path.exists():
        win_totals, metric_sums, metric_sq_sums = _load_row_manifest_aggregates(
            row_manifest_path, authenticate=authenticate_replay, temp_dir=temp_dir
        )
        games_completed = win_totals.games_completed
        recovered_metric_state = collect_metrics or collect_rows
        LOGGER.info(
            "Recovered aggregates from row shards",
            extra={
                "stage": "simulation",
                "games_completed": games_completed,
                "manifest_path": str(row_manifest_path),
            },
        )

    elif (
        can_resume_from_artifacts
        and metrics_manifest_path is not None
        and metrics_manifest_path.exists()
    ):
        recovered_wins, recovered_sums, recovered_sq_sums = _load_metric_chunk_aggregates(
            metrics_manifest_path, authenticate=authenticate_replay, temp_dir=temp_dir
        )
        metric_sums = recovered_sums
        metric_sq_sums = recovered_sq_sums
        recovered_metric_state = collect_metrics or collect_rows
        if recovered_wins is not None:
            win_totals = recovered_wins
            games_completed = win_totals.games_completed
        else:
            LOGGER.warning(
                "Metric chunk recovery could not rebuild win totals; falling back to checkpoint counts",
                extra={
                    "stage": "simulation",
                    "manifest_path": str(metrics_manifest_path),
                    "checkpoint_path": str(ckpt_path),
                },
            )
        LOGGER.info(
            "Recovered aggregates from metric chunks",
            extra={
                "stage": "simulation",
                "games_completed": games_completed,
                "manifest_path": str(metrics_manifest_path),
            },
        )

    record_coverage = recovered is not None or (
        checkpoint_loader is not None
        and checkpoint_sidecar is not None
        and not completed_shuffle_indices
        and not completed_chunk_indices
        and not recovered_metric_state
        and payload is None
    )
    row_records: list[dict[str, Any]] | None = (
        recovered.rows
        if recovered is not None
        else ([] if record_coverage and row_sidecar is not None and collect_rows else None)
    )
    metric_records: list[dict[str, Any]] | None = (
        recovered.metrics
        if recovered is not None
        else (
            []
            if record_coverage
            and metric_chunk_sidecar is not None
            and (collect_metrics or collect_rows)
            else None
        )
    )
    if metric_chunk_directory is None and (collect_metrics or collect_rows):
        if metric_sums is None:
            metric_sums, metric_sq_sums = _empty_metric_aggregates()
    elif (
        metric_chunk_directory is not None
        and not recovered_metric_state
        and (metric_sums is None or metric_sq_sums is None)
    ):
        metric_sums = None
        metric_sq_sums = None

    # Metric-chunk publication defers the ordinary final reduction. Keep a
    # bounded running aggregate for certified periodic checkpoints only.
    periodic_sums = periodic_squares = None
    if record_coverage and metric_records is not None:
        periodic_sums, periodic_squares = _empty_metric_aggregates()
        if metric_sums is not None and metric_sq_sums is not None:
            _reduce_metric_chunk_payloads(
                {0: (metric_sums, metric_sq_sums)}, periodic_sums, periodic_squares
            )

    # Workers can publish the rows of a block before the parent receives its
    # metrics. Repair just those blocks, without scheduling their durable games.
    rows_for_metric_repair: dict[int, list[dict[str, Any]]] = defaultdict(list)
    if (
        resume
        and row_manifest_path is not None
        and metric_chunk_directory is not None
        and metric_chunk_sidecar is not None
        and metrics_manifest_path is not None
    ):
        published_blocks = _manifest_int_set(metrics_manifest_path, "process_block_index")
        for record in iter_manifest(row_manifest_path):
            block = int(record["shuffle_index"]) // shuffles_per_chunk + 1
            if block not in published_blocks:
                rows_for_metric_repair[block].append(record)
        for block, records in list(rows_for_metric_repair.items()):
            start = (block - 1) * shuffles_per_chunk
            if len(records) != min(shuffles_per_chunk, cfg.num_shuffles - start):
                continue
            rebuilt = _rebuild_metric_block(
                cfg,
                global_seed=global_seed,
                chunk_index=block,
                rows_path=row_manifest_path,
                row_records=records,
                metric_dir=metric_chunk_directory,
                sidecar=metric_chunk_sidecar,
                oracle_game_profile=oracle_game_profile,
            )
            if rebuilt is None:
                raise ValueError(f"metric block {block} was not published")
            if metric_records is not None:
                metric_records.append(rebuilt)
            completed_chunk_indices.add(block)
            del rows_for_metric_repair[block]
        checkpoint_meta["completed_process_block_indices"] = sorted(completed_chunk_indices)

    mp_context = parallel.resolve_mp_context(cfg.mp_start_method)
    pending_items = partial(
        _iter_pending_chunk_items,
        num_shuffles=cfg.num_shuffles,
        shuffles_per_chunk=shuffles_per_chunk,
        global_seed=global_seed,
        k=cfg.n_players,
        deterministic_batch_size=cfg.deterministic_batch_size,
        completed_shuffle_indices=completed_shuffle_indices,
        completed_chunk_indices=completed_chunk_indices,
    )
    remaining_chunk_count = 0
    for block, _ in pending_items():
        if metric_chunk_directory is not None and metric_chunk_sidecar is not None:
            path = metric_chunk_directory / f"metrics_{block:06d}.parquet"
            if sidecar_path(path).is_file():
                raise ValueError(f"sealed metric shard has no scheduled manifest ownership: {path}")
        remaining_chunk_count += 1
    chunk_items = pending_items()

    resolved_n_jobs = parallel.normalize_n_jobs(n_jobs)
    if policy_metadata:
        policy_effective = policy_metadata.get("effective_workers")
        if policy_effective is not None and int(cast(Any, policy_effective)) != resolved_n_jobs:
            raise parallel.ProcessPoolTopologyError(
                "simulation execution-policy handoff mismatch: "
                f"policy_effective={policy_effective}, run_tournament={resolved_n_jobs}"
            )

    LOGGER.info(
        "Tournament run start",
        extra={
            "stage": "simulation",
            "n_players": cfg.n_players,
            "num_shuffles": cfg.num_shuffles,
            "global_seed": global_seed,
            "n_jobs": resolved_n_jobs,
            "chunks": remaining_chunk_count,
            "collect_metrics": collect_metrics,
            "collect_rows": collect_rows,
            "row_dir": str(row_output_directory) if row_output_directory else None,
            "checkpoint_path": str(ckpt_path),
            "resume": resume,
        },
    )
    total_games = cfg.num_shuffles * cfg.games_per_shuffle
    checkpoint_progress = ScheduledProgressLogger(
        LOGGER,
        label=f"Tournament {cfg.n_players}p checkpoint",
        schedule=cfg.progress_logging,
        unit="games",
        total=total_games,
    )

    if collect_metrics or collect_rows:
        manifest_path = row_manifest_path
        chunk_kwargs: dict[str, Any] = {
            "collect_rows": collect_rows,
            "row_dir": row_output_directory,
            "manifest_path": manifest_path,
        }
        if row_sidecar is not None:
            chunk_kwargs["row_sidecar"] = row_sidecar
        chunk_fn: Callable[[Sequence[ShuffleTask]], object] = partial(
            _run_chunk_metrics, **chunk_kwargs
        )
    else:
        chunk_fn = _run_chunk

    collected_metric_chunks: dict[
        int,
        Tuple[
            Dict[str, Dict[int | str, float]],
            Dict[str, Dict[int | str, float]],
        ],
    ] = {}
    capture_rows = row_records is not None or bool(rows_for_metric_repair)
    chunk_wrapper = partial(_run_chunk_item, chunk_fn=chunk_fn, record_coverage=capture_rows)
    telemetry_started = time.monotonic()
    starting_games = win_totals.games_attempted
    starting_shuffles = len(completed_shuffle_indices)
    last_progress_at = telemetry_started
    last_progress_games = win_totals.games_attempted
    scheduler_state: dict[str, object] = {
        "executor_mode": "intentional_serial" if resolved_n_jobs == 1 else "process_pool",
        "requested_workers": policy_metadata.get("requested_workers", n_jobs),
        "resolved_workers": policy_metadata.get("resolved_workers", resolved_n_jobs),
        "effective_workers": resolved_n_jobs,
        "created_workers": 0,
        "live_workers": 0,
        "peak_live_workers": 0,
        "pending_work_units": 0,
        "in_flight_work_units": 0,
        "scheduler_event": "pre_first_submission",
    }
    latest_checkpoint_at: str | None = None
    latest_checkpoint_games = win_totals.games_attempted if payload is not None else 0

    def progress_payload() -> dict[str, object]:
        elapsed = max(0.0, time.monotonic() - telemetry_started)
        completed_shuffles = len(completed_shuffle_indices)
        completed_chunks = len(completed_chunk_indices)
        completed_games_now = win_totals.games_attempted
        cumulative_rate = (
            max(0, completed_games_now - starting_games) / elapsed if elapsed > 0 else 0.0
        )
        remaining_games = max(0, total_games - completed_games_now)
        return {
            "root_seed": global_seed,
            "current_player_count": cfg.n_players,
            "planned_shuffles": cfg.num_shuffles,
            "completed_shuffles": completed_shuffles,
            "planned_chunks": (cfg.num_shuffles + shuffles_per_chunk - 1) // shuffles_per_chunk,
            "completed_chunks": completed_chunks,
            "planned_games": total_games,
            "starting_games": starting_games,
            "starting_shuffles": starting_shuffles,
            "reused_attempted_games": starting_games,
            "reused_shuffles": starting_shuffles,
            "newly_simulated_games": max(0, completed_games_now - starting_games),
            "recovery": None,
            "observation_started_monotonic": telemetry_started,
            "completed_games": completed_games_now,
            "percent_complete": (
                100.0 * completed_games_now / total_games if total_games else 100.0
            ),
            "cumulative_games_per_second": cumulative_rate,
            "recent_games_per_second": scheduler_state.get("recent_games_per_second", 0.0),
            "eta_seconds": (
                0.0
                if remaining_games == 0
                else (remaining_games / cumulative_rate if cumulative_rate > 0 else None)
            ),
            "latest_checkpoint_utc": latest_checkpoint_at,
            "latest_checkpoint_games": latest_checkpoint_games,
            "durable_shuffles": completed_shuffles,
            "elapsed_phase_seconds": elapsed,
            **scheduler_state,
        }

    def update_scope(*, phase: str = "simulation", state: str = "working") -> None:
        if scope is not None:
            scope.update(phase=phase, state=state, progress=progress_payload())

    def scheduler_progress(event: Mapping[str, object]) -> None:
        event_name = str(event.get("event", "working"))
        for source, target in (
            ("requested_workers", "requested_workers"),
            ("resolved_workers", "resolved_workers"),
            ("effective_workers", "effective_workers"),
            ("created_workers", "created_workers"),
            ("live_workers", "live_workers"),
            ("peak_live_workers", "peak_live_workers"),
            ("cleanly_terminated_workers", "cleanly_terminated_workers"),
            ("executor_construction_seconds", "executor_construction_seconds"),
            ("executor_shutdown_seconds", "executor_shutdown_seconds"),
            ("pending", "pending_work_units"),
        ):
            if source in event:
                scheduler_state[target] = event[source]
        scheduler_state["in_flight_work_units"] = event.get(
            "pending", scheduler_state.get("in_flight_work_units", 0)
        )
        scheduler_state["scheduler_event"] = event_name
        if "executor_mode" in event:
            scheduler_state["executor_mode"] = event["executor_mode"]
        phase = (
            "simulation_executor_startup"
            if event_name
            in {
                "executor_start",
                "executor_constructed",
                "executor_ready",
            }
            else "simulation"
        )
        state = {
            "schedule_check": "checking_memory_admission",
            "waiting_on_futures": "waiting_on_futures",
            "cancelling": "cancelling",
            "cancelled": "interrupted_cleanup",
            "executor_creation_failed": "executor_creation_failure",
        }.get(event_name, "working")
        update_scope(phase=phase, state=state)

    progress_endpoint = (
        recorder.create_worker_progress_endpoint(scope.scope, mp_context=mp_context)
        if recorder is not None and scope is not None and resolved_n_jobs > 1
        else None
    )
    update_scope(phase="simulation_executor_startup")

    try:
        for chunk_index, block_tasks, result in parallel.process_map(
            chunk_wrapper,
            chunk_items,
            n_jobs=resolved_n_jobs,
            initializer=_init_worker,
            initargs=(strategies, cfg, oracle_game_profile, progress_endpoint),
            window=max_in_flight_per_worker * resolved_n_jobs,
            mp_context=mp_context,
            memory_guard=memory_guard,
            progress_callback=scheduler_progress,
        ):
            written_rows: list[dict[str, Any]] = []
            if capture_rows:
                result, written_rows = cast(tuple[object, list[dict[str, Any]]], result)
            if row_records is not None:
                row_records.extend(written_rows)
            if collect_metrics or collect_rows:
                wins, sums, sqs = cast(
                    Tuple[
                        Counter[int | str],
                        Dict[str, Dict[int | str, float]],
                        Dict[str, Dict[int | str, float]],
                    ],
                    result,
                )
                if record_coverage and not (
                    _exact_metric_totals(sums) and _exact_metric_totals(sqs)
                ):
                    record_coverage = False
                win_totals.absorb(wins)
                chunk_games = (
                    wins.games_completed
                    if isinstance(wins, OutcomeCounter)
                    else int(sum(wins.values()))
                )
                games_completed = win_totals.games_completed
                if metric_chunk_directory is not None:
                    prior_rows = rows_for_metric_repair.pop(chunk_index, None)
                    if prior_rows is not None:
                        assert row_manifest_path is not None and metric_chunk_sidecar is not None
                        metric_record = _rebuild_metric_block(
                            cfg,
                            global_seed=global_seed,
                            chunk_index=chunk_index,
                            rows_path=row_manifest_path,
                            row_records=[*prior_rows, *written_rows],
                            metric_dir=metric_chunk_directory,
                            sidecar=metric_chunk_sidecar,
                            oracle_game_profile=oracle_game_profile,
                        )
                    else:
                        metric_record = _publish_metric_block(
                            metric_chunk_directory,
                            chunk_index=chunk_index,
                            block_tasks=block_tasks,
                            global_seed=global_seed,
                            wins=wins,
                            sums=sums,
                            sqs=sqs,
                            sidecar=metric_chunk_sidecar,
                            oracle_game_profile=oracle_game_profile,
                            direct_roster_sha=cfg._direct_roster_sha,
                        )
                    if metric_records is not None and metric_record is not None:
                        metric_records.append(metric_record)
                    LOGGER.info(
                        "Metrics chunk written",
                        extra={
                            "stage": "simulation",
                            "chunk_index": chunk_index,
                            "rows": metric_record["rows"] if metric_record is not None else None,
                            "path": str(
                                metric_chunk_directory / f"metrics_{chunk_index:06d}.parquet"
                            ),
                        },
                    )
                    collected_metric_chunks[chunk_index] = (sums, sqs)
                    if (
                        record_coverage
                        and periodic_sums is not None
                        and periodic_squares is not None
                    ):
                        _reduce_metric_chunk_payloads(
                            {chunk_index: (sums, sqs)}, periodic_sums, periodic_squares
                        )
                else:
                    if metric_sums is None or metric_sq_sums is None:
                        raise RuntimeError("Metric-only checkpoint aggregates are unavailable")
                    # The checkpoint is the only recovery source in this mode, so
                    # commit statistics before advancing ownership below.
                    _reduce_metric_chunk_payloads(
                        {chunk_index: (sums, sqs)}, metric_sums, metric_sq_sums
                    )
                LOGGER.debug(
                    "Chunk processed",
                    extra={
                        "stage": "simulation",
                        "chunk_index": chunk_index,
                        "wins": chunk_games,
                    },
                )
            else:
                chunk_wins = cast(Counter[int | str], result)
                win_totals.absorb(chunk_wins)
                chunk_games = int(sum(chunk_wins.values()))
                games_completed = win_totals.games_completed
                LOGGER.debug(
                    "Chunk processed",
                    extra={
                        "stage": "simulation",
                        "chunk_index": chunk_index,
                        "wins": chunk_games,
                    },
                )

            completed_shuffle_indices.update(task.shuffle_index for task in block_tasks)
            completed_chunk_indices.add(chunk_index)
            checkpoint_meta["completed_shuffle_indices"] = sorted(completed_shuffle_indices)
            checkpoint_meta["completed_process_block_indices"] = sorted(completed_chunk_indices)
            now = time.perf_counter()
            recent_elapsed = max(0.0, time.monotonic() - last_progress_at)
            recent_games = max(0, win_totals.games_attempted - last_progress_games)
            scheduler_state["recent_games_per_second"] = (
                recent_games / recent_elapsed if recent_elapsed > 0 else 0.0
            )
            last_progress_at = time.monotonic()
            last_progress_games = win_totals.games_attempted
            if now - last_ckpt >= cfg.ckpt_every_sec:
                checkpoint_meta.pop("partial_aggregate", None)
                saved_sums, saved_squares = metric_sums, metric_sq_sums
                if record_coverage:
                    coverage_sums = periodic_sums if periodic_sums is not None else metric_sums
                    coverage_squares = (
                        periodic_squares if periodic_squares is not None else metric_sq_sums
                    )
                    receipt = _partial_aggregate_receipt(
                        cfg,
                        covered=completed_shuffle_indices,
                        wins=win_totals,
                        sums=coverage_sums,
                        squares=coverage_squares,
                        rows=row_records,
                        metrics=metric_records,
                    )
                    if receipt is not None:
                        checkpoint_meta["partial_aggregate"] = receipt
                        saved_sums, saved_squares = coverage_sums, coverage_squares
                _save_checkpoint(
                    ckpt_path,
                    win_totals,
                    saved_sums,
                    saved_squares,
                    meta=checkpoint_meta,
                    sidecar=checkpoint_sidecar,
                    temp_dir=temp_dir,
                )
                checkpoint_progress.maybe_log(
                    win_totals.games_attempted,
                    detail=(
                        f"chunk {len(completed_chunk_indices)}/"
                        f"{(cfg.num_shuffles + shuffles_per_chunk - 1) // shuffles_per_chunk}, "
                        f"checkpoint {ckpt_path.name}"
                    ),
                    extra={
                        "stage": "simulation",
                        "chunk_index": chunk_index,
                        "chunks_total": remaining_chunk_count,
                        "games": games_completed,
                        "games_completed": games_completed,
                        "games_attempted": win_totals.games_attempted,
                        "games_safety_limit": win_totals.games_safety_limit,
                        "path": str(ckpt_path),
                    },
                )
                latest_checkpoint_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                latest_checkpoint_games = win_totals.games_attempted
                last_ckpt = now
            update_scope()

        if (
            (collect_metrics or collect_rows)
            and metric_sums is not None
            and metric_sq_sums is not None
        ):
            _reduce_metric_chunk_payloads(collected_metric_chunks, metric_sums, metric_sq_sums)

        if (
            metric_chunk_directory is not None
            and (collect_metrics or collect_rows)
            and (metric_sums is None or metric_sq_sums is None)
        ):
            if metrics_manifest_path is None or not metrics_manifest_path.exists():
                raise FileNotFoundError(
                    f"Missing metrics manifest required for resume-safe recovery: {metrics_manifest_path}"
                )
            recovered_wins, metric_sums, metric_sq_sums = _load_metric_chunk_aggregates(
                metrics_manifest_path
            )
            if record_coverage:
                # The legacy metric-chunk path reads its disk aggregates here.
                # Check those totals against the actual worker contributions
                # before attaching their shard receipts to this checkpoint.
                expected_sums, expected_squares = _empty_metric_aggregates()
                _reduce_metric_chunk_payloads(
                    collected_metric_chunks, expected_sums, expected_squares
                )
                record_coverage = (
                    recovered_wins is not None
                    and recovered_wins == win_totals
                    and recovered_wins.games_attempted == win_totals.games_attempted
                    and recovered_wins.games_completed == win_totals.games_completed
                    and recovered_wins.games_safety_limit == win_totals.games_safety_limit
                    and recovered_wins.attempted_exposures == win_totals.attempted_exposures
                    and recovered_wins.completed_exposures == win_totals.completed_exposures
                    and recovered_wins.safety_limit_exposures == win_totals.safety_limit_exposures
                    and all(
                        {key: value for key, value in actual[label].items() if value}
                        == {key: value for key, value in expected[label].items() if value}
                        for actual, expected in (
                            (metric_sums, expected_sums),
                            (metric_sq_sums, expected_squares),
                        )
                        for label in METRIC_LABELS
                    )
                )
            if recovered_wins is not None:
                win_totals = recovered_wins
                games_completed = win_totals.games_completed

    finally:
        if recorder is not None:
            recorder.close_worker_progress_endpoint(progress_endpoint)
        install_worker_progress_endpoint(None)

    checkpoint_meta.pop("partial_aggregate", None)
    if recovered is not None and metric_records is not None and record_coverage:
        # The uninterrupted metric-chunk reader emits an explicit zero for
        # every supported strategy. Preserve that representation on recovery.
        strategy_order = sorted(win_totals.attempted_exposures, key=str)
        counts = win_totals.outcome_payload()
        for key in ("attempted_exposures", "completed_exposures", "safety_limit_exposures"):
            counts[key] = {strategy: counts[key].get(strategy, 0) for strategy in strategy_order}
        win_totals = _coerce_counter(
            {strategy: win_totals[strategy] for strategy in strategy_order}, counts
        )
        for values in (metric_sums, metric_sq_sums):
            if values is not None:
                for label in METRIC_LABELS:
                    values[label] = defaultdict(
                        float,
                        {strategy: values[label].get(strategy, 0.0) for strategy in strategy_order},
                    )
    coverage = (
        _complete_aggregate_coverage(
            cfg,
            win_totals=win_totals,
            sums=metric_sums,
            squares=metric_sq_sums,
            row_records=row_records,
            metric_records=metric_records,
        )
        if record_coverage
        else None
    )
    if coverage is not None:
        checkpoint_meta["complete_aggregate"] = coverage
    _save_checkpoint(
        ckpt_path,
        win_totals,
        metric_sums if (collect_metrics or collect_rows) else None,
        metric_sq_sums if (collect_metrics or collect_rows) else None,
        meta=checkpoint_meta,
        sidecar=checkpoint_sidecar,
        temp_dir=temp_dir,
    )
    latest_checkpoint_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    latest_checkpoint_games = win_totals.games_attempted
    scheduler_state["scheduler_event"] = "checkpoint_publication"
    update_scope(phase="simulation_checkpoint_publication", state="publishing")
    if (
        write_final_metrics_artifact
        and (collect_metrics or collect_rows)
        and metric_sums is not None
        and metric_sq_sums is not None
    ):
        metrics_rows = []
        for label in METRIC_LABELS:
            sums_for_label = metric_sums.get(label, {})
            squares_for_label = metric_sq_sums.get(label, {})
            for strat, total in sums_for_label.items():
                metrics_rows.append(
                    {
                        "metric": label,
                        "strategy": strat,
                        "sum": float(total),
                        "square_sum": float(squares_for_label.get(strat, 0.0)),
                    }
                )

        fields: list[pa.Field] = [
            pa.field("metric", pa.string()),
            pa.field("strategy", pa.int32()),
            pa.field("sum", pa.float64()),
            pa.field("square_sum", pa.float64()),
        ]
        metrics_table = pa.Table.from_pylist(
            metrics_rows,
            schema=pa.schema(fields),
        )
        metrics_path = ckpt_path.with_name(f"{cfg.n_players}p_metrics.parquet")
        write_parquet_atomic(metrics_table, metrics_path, temp_dir=temp_dir)
        LOGGER.info(
            "Per-table metrics written",
            extra={
                "stage": "simulation",
                "n_players": cfg.n_players,
                "rows": metrics_table.num_rows,
                "path": str(metrics_path),
            },
        )
    LOGGER.info(
        "Tournament run complete after %d attempted games",
        win_totals.games_attempted,
        extra={
            "stage": "simulation",
            "games": win_totals.games_attempted,
            "games_attempted": win_totals.games_attempted,
            "games_completed": games_completed,
            "games_safety_limit": win_totals.games_safety_limit,
            "n_players": cfg.n_players,
            "chunks": remaining_chunk_count,
            "checkpoint_path": str(ckpt_path),
        },
    )
    if recorder is not None and scope is not None:
        recorder.record_completion_summary(
            f"{scope.scope}:simulation:k={cfg.n_players}",
            stage="simulation",
            summary={**progress_payload(), "recovery_phases": scope.recovery_summary()},
        )
    return None
