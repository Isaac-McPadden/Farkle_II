# ruff: noqa: ARG005 ARG003 ARG002 ARG001 E402
"""
Tests for the metric-collecting helpers in run_tournament.py.

These tests patch the heavy game logic so that no real games are played. They
focus on the aggregation logic in _run_chunk_metrics and its optional row
logging behavior.
"""

from __future__ import annotations

import pickle
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist
from types import ModuleType
from typing import Any, Iterator

import pytest

# pytestmark = pytest.mark.xfail(
#     reason=(
#         "Metric chunk aggregation is currently non-deterministic; "
#         "tracked at https://github.com/Isaac-McPadden/Farkle_II/issues/201"
#     ),
#     strict=False,
# )

pytest.importorskip("pyarrow")
pytest.importorskip("pyarrow.parquet")

# Farkle depends on numba at import time. Provide a light-weight stub so the
# test suite can run without the real dependency installed.
sys.modules.setdefault(
    "numba",
    types.SimpleNamespace(jit=lambda *a, **k: (lambda f: f), njit=lambda *a, **k: (lambda f: f)),  # type: ignore  # noqa: ARG005
)
# Stats helpers depend on SciPy ?+? provide a minimal stub


def _ppf(q, loc=0.0, scale=1.0) -> float:  # noqa: ANN001
    return NormalDist(mu=loc, sigma=scale).inv_cdf(q)


def _isf(q, loc=0.0, scale=1.0) -> float:  # noqa: ANN001
    return NormalDist(mu=loc, sigma=scale).inv_cdf(1 - q)


scipy_stats_stub = types.SimpleNamespace(norm=types.SimpleNamespace(ppf=_ppf, isf=_isf))
scipy_mod = ModuleType("scipy")
scipy_mod.stats = scipy_stats_stub  # type: ignore
sys.modules.setdefault("scipy", scipy_mod)
sys.modules.setdefault("scipy.stats", scipy_stats_stub)  # type: ignore

import pyarrow as pa
import pyarrow.parquet as pq

import farkle.simulation.run_tournament as rt
from farkle.simulation.strategies import ThresholdStrategy
from farkle.utils import manifest


@pytest.fixture(autouse=True)
def silence_logging(monkeypatch):
    """Mute info/error logs from run_tournament during tests."""
    monkeypatch.setattr(rt.LOGGER, "info", lambda *a, **k: None)
    monkeypatch.setattr(rt.LOGGER, "error", lambda *a, **k: None)


# ---------------------------------------------------------------------------
# Dummy helper for deterministic results
# ---------------------------------------------------------------------------


def _fake_play_one_shuffle(task: rt.ShuffleTask | int, *, collect_rows: bool = False) -> tuple[
    Counter[int | str],
    dict[str, dict[int | str, float]],
    dict[str, dict[int | str, float]],
    list[dict[str, object]],
]:
    """Return simple deterministic aggregates based on the seed."""
    seed = task.shuffle_seed if isinstance(task, rt.ShuffleTask) else task
    winner = seed
    wins: Counter[int | str] = Counter({winner: 1})
    sums: dict[str, dict[int | str, float]] = {
        label: defaultdict(float, {winner: float(seed)}) for label in rt.METRIC_LABELS
    }
    sq: dict[str, dict[int | str, float]] = {
        label: defaultdict(float, {winner: float(seed * seed)}) for label in rt.METRIC_LABELS
    }
    n_players = rt._STATE.cfg.n_players if rt._STATE is not None else 2
    row: dict[str, object] = {
        "root_seed": seed,
        "k": n_players,
        "shuffle_index": seed,
        "game_index": 0,
        "deterministic_batch_id": 0,
        "shuffle_seed": seed,
        "termination_status": "completed",
        "hit_safety_limit": False,
        "outcome_schema_version": 2,
        "winner_seat": "P1",
        "winner_strategy": winner,
        "game_seed": seed,
        "rng_scheme_version": 2,
        "rng_purpose_namespace": 102,
        "seat_ranks": [f"P{seat}" for seat in range(1, n_players + 1)],
        "winning_score": seed,
        "victory_margin": 0,
        "n_rounds": seed,
    }
    for seat in range(1, n_players + 1):
        prefix = f"P{seat}_"
        row.update(
            {
                f"{prefix}score": seed,
                f"{prefix}farkles": seed,
                f"{prefix}rolls": seed,
                f"{prefix}highest_turn": seed,
                f"{prefix}strategy": winner if seat == 1 else seed + seat,
                f"{prefix}rank": seat,
                f"{prefix}loss_margin": 0,
                f"{prefix}smart_five_uses": seed,
                f"{prefix}n_smart_five_dice": seed,
                f"{prefix}smart_one_uses": seed,
                f"{prefix}n_smart_one_dice": seed,
                **{f"{prefix}{field}": seed for field in rt.HOT_DICE_FIELDS},
                f"{prefix}n_turns": seed,
                f"{prefix}hit_max_rounds": False,
            }
        )
    rows = [row] if collect_rows else []
    return wins, sums, sq, rows


# ---------------------------------------------------------------------------
# Shared helpers for run_tournament tests
# ---------------------------------------------------------------------------


def _mini_strategies(count: int = 6) -> list[ThresholdStrategy]:
    return [ThresholdStrategy(40 + 5 * i, 1 + i % 3, True, True) for i in range(count)]


def _mini_roster_meta() -> dict[str, str | int]:
    strategies = rt._prepare_public_helper_strategies(_mini_strategies())
    return {
        "tournament_method_version": rt.TOURNAMENT_METHOD_VERSION,
        "ordered_strategy_roster": rt.ordered_roster_digest(
            strategies, rt.build_strategy_manifest(strategies)
        ),
    }


def _install_serial_process_map(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_process_map(
        func, iterable, *, initializer=None, initargs=(), **kwargs
    ) -> Iterator[Any]:
        if initializer is not None:
            initializer(*initargs)
        for item in iterable:
            yield func(item)

    monkeypatch.setattr(rt.parallel, "process_map", fake_process_map)


def _setup_serial_run(monkeypatch: pytest.MonkeyPatch) -> list[ThresholdStrategy]:
    strategies = _mini_strategies()
    monkeypatch.setattr(
        rt, "generate_strategy_grid", lambda *a, **kw: (strategies, None), raising=True
    )

    def fake_measure(
        sample_strategies, sample_games: int = 2_000, seed: int = 0
    ) -> float:  # noqa: ARG001
        n_players = max(1, len(sample_strategies))
        return 8_160 / n_players

    monkeypatch.setattr(rt, "_measure_throughput", fake_measure, raising=True)
    monkeypatch.setattr(
        rt.urandom,
        "coordinate_seed",
        lambda _purpose, *, root_seed, shuffle_index=0, **_kwargs: root_seed + shuffle_index,
        raising=True,
    )
    _install_serial_process_map(monkeypatch)
    return strategies


def _row_record(seed: int) -> dict[str, object]:
    row = {
        "k": 2,
        "game_seed": seed,
        "termination_status": "completed",
        "outcome_schema_version": 2,
        "winner_seat": "P1",
        "winner_strategy": seed,
        "winning_score": seed,
        "n_rounds": seed,
        "P1_strategy": seed,
        "P2_strategy": seed + 1,
    }
    for suffix in (
        "farkles",
        "rolls",
        "highest_turn",
        "smart_five_uses",
        "n_smart_five_dice",
        "smart_one_uses",
        "n_smart_one_dice",
        *rt.HOT_DICE_FIELDS,
        "hit_max_rounds",
    ):
        row[f"P1_{suffix}"] = seed
    return row


def _write_row_shard(row_dir: Path, seed: int) -> None:
    row_dir.mkdir(parents=True, exist_ok=True)
    path = row_dir / f"rows_resume_{seed}.parquet"
    pq.write_table(pa.Table.from_pylist([_row_record(seed)]), path)
    manifest.append_manifest_line(
        row_dir / "manifest.jsonl",
        {
            **_mini_roster_meta(),
            "path": path.name,
            "rows": 1,
            "shuffle_index": seed,
            "shuffle_seed": seed,
            "n_players": 2,
        },
        add_timestamp=False,
    )


def _write_metric_chunk(metrics_dir: Path, chunk_index: int, strategy: int) -> None:
    metrics_dir.mkdir(parents=True, exist_ok=True)
    path = metrics_dir / f"metrics_{chunk_index:06d}.parquet"
    rows = [
        {
            "metric": label,
            "strategy": strategy,
            "sum": float(strategy),
            "square_sum": float(strategy * strategy),
            "wins": 1,
        }
        for label in rt.METRIC_LABELS
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)
    manifest.append_manifest_line(
        metrics_dir / "metrics_manifest.jsonl",
        {
            **_mini_roster_meta(),
            "path": path.name,
            "chunk_index": chunk_index,
            "n_players": 2,
        },
        add_timestamp=False,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_run_chunk_metrics_accumulates(monkeypatch):
    monkeypatch.setattr(rt, "_play_one_shuffle", _fake_play_one_shuffle, raising=True)

    wins, sums, sqs = rt._run_chunk_metrics([1, 2], collect_rows=False)

    assert wins == Counter({1: 1, 2: 1})
    for label in rt.METRIC_LABELS:
        assert sums[label][1] == 1
        assert sums[label][2] == 2
        assert sqs[label][1] == 1
        assert sqs[label][2] == 4


def test_reduce_metric_chunk_payloads_is_deterministic() -> None:
    def _chunk_payload(
        value: float,
    ) -> tuple[
        dict[str, dict[int | str, float]],
        dict[str, dict[int | str, float]],
    ]:
        sums: dict[str, dict[int | str, float]] = {
            label: defaultdict(float, {"A": value}) for label in rt.METRIC_LABELS
        }
        sqs: dict[str, dict[int | str, float]] = {
            label: defaultdict(float, {"A": value * value}) for label in rt.METRIC_LABELS
        }
        return sums, sqs

    collected_in_completion_order = {2: _chunk_payload(0.1), 1: _chunk_payload(0.2)}
    collected_in_reverse_completion_order = {1: _chunk_payload(0.2), 2: _chunk_payload(0.1)}

    sums_a: dict[str, dict[int | str, float]] = {
        label: defaultdict(float) for label in rt.METRIC_LABELS
    }
    sqs_a: dict[str, dict[int | str, float]] = {
        label: defaultdict(float) for label in rt.METRIC_LABELS
    }
    sums_b: dict[str, dict[int | str, float]] = {
        label: defaultdict(float) for label in rt.METRIC_LABELS
    }
    sqs_b: dict[str, dict[int | str, float]] = {
        label: defaultdict(float) for label in rt.METRIC_LABELS
    }

    rt._reduce_metric_chunk_payloads(collected_in_completion_order, sums_a, sqs_a)
    rt._reduce_metric_chunk_payloads(collected_in_reverse_completion_order, sums_b, sqs_b)

    assert sums_a == sums_b
    assert sqs_a == sqs_b


def test_run_chunk_metrics_row_logging(monkeypatch, tmp_path):
    monkeypatch.setattr(rt, "_play_one_shuffle", _fake_play_one_shuffle, raising=True)
    monkeypatch.setattr(rt, "getpid", lambda: 42)
    monkeypatch.setattr(rt, "_STATE", None)
    rt._init_worker(_mini_strategies(4), rt.TournamentConfig(n_players=2))

    recorded: dict[str, Any] = {}

    def fake_run_streaming_shard(**kwargs) -> None:
        batches = list(kwargs["batch_iter"])
        recorded.update(
            {
                "out_path": Path(kwargs["out_path"]),
                "manifest_path": Path(kwargs["manifest_path"]),
                "schema": kwargs["schema"],
                "batches": batches,
                "extra": kwargs.get("manifest_extra"),
            }
        )
        if batches:
            recorded["rows"] = batches[0].to_pylist()

    monkeypatch.setattr(rt, "run_streaming_shard", fake_run_streaming_shard)

    manifest = tmp_path / "manifest.jsonl"
    wins, sums, sqs = rt._run_chunk_metrics(
        [3], collect_rows=True, row_dir=tmp_path, manifest_path=manifest
    )

    assert recorded["rows"][0]["game_seed"] == 3
    assert recorded["rows"][0]["winner_strategy"] == 3
    assert recorded["rows"][0]["termination_status"] == "completed"
    assert recorded["out_path"] == tmp_path / "rows_3_2p_000000000000.parquet"
    assert recorded["manifest_path"] == manifest
    assert recorded["schema"].field("winner_strategy") == pa.field(
        "winner_strategy", pa.int32(), nullable=True
    )
    assert recorded["schema"].field("P1_rank") == pa.field("P1_rank", pa.int8(), nullable=True)
    assert recorded["batches"] and isinstance(recorded["batches"][0], pa.Table)
    assert recorded["extra"] == {
        "path": "rows_3_2p_000000000000.parquet",
        "root_seed": 3,
        "n_players": 2,
        "shuffle_index": 0,
        "shuffle_seed": 3,
        "deterministic_batch_id": 0,
        "rng_scheme_version": 2,
        "rng_purpose_namespace": 100,
        "outcome_schema_version": 2,
        "tournament_method_version": rt.TOURNAMENT_METHOD_VERSION,
        "pid": 42,
    }


def test_run_chunk_metrics_row_logging_with_worker_state(monkeypatch, tmp_path):
    monkeypatch.setattr(rt, "_play_one_shuffle", _fake_play_one_shuffle, raising=True)
    monkeypatch.setattr(rt, "getpid", lambda: 84)
    monkeypatch.setattr(rt, "_STATE", None)

    recorded: dict[str, Any] = {}

    def fake_run_streaming_shard(**kwargs) -> None:
        recorded["extra"] = kwargs.get("manifest_extra")

    monkeypatch.setattr(rt, "run_streaming_shard", fake_run_streaming_shard)

    rt._init_worker(_mini_strategies(4), rt.TournamentConfig(n_players=2))

    rt._run_chunk_metrics(
        [5], collect_rows=True, row_dir=tmp_path, manifest_path=tmp_path / "m.jsonl"
    )

    assert recorded["extra"]["n_players"] == 2


def test_save_checkpoint_round_trip(tmp_path):
    wins: Counter[int | str] = Counter({"A": 2})
    sums: dict[str, dict[int | str, float]] = {
        label: defaultdict(float, {"A": 1.0}) for label in rt.METRIC_LABELS
    }
    sqs: dict[str, dict[int | str, float]] = {
        label: defaultdict(float, {"A": 2.0}) for label in rt.METRIC_LABELS
    }

    ckpt = tmp_path / "ckpt.pkl"
    rt._save_checkpoint(ckpt, wins, sums, sqs)

    payload = pickle.loads(ckpt.read_bytes())

    assert payload["win_totals"] == wins
    assert payload["metric_sums"] == sums
    assert payload["metric_square_sums"] == sqs


def test_save_checkpoint_wins_only(tmp_path):
    """_save_checkpoint should omit metric keys when sums/sqs are None."""

    wins: Counter[int | str] = Counter({"X": 7})
    ckpt = tmp_path / "ckpt.pkl"

    rt._save_checkpoint(ckpt, wins, None, None)

    payload = pickle.loads(ckpt.read_bytes())

    assert payload == {"win_totals": wins}


def test_save_checkpoint_persists_explicit_mixed_outcome_counts(tmp_path: Path) -> None:
    wins = rt.OutcomeCounter({"A": 1})
    wins.attempted_exposures.update({"A": 2, "B": 2})
    wins.completed_exposures.update({"A": 1, "B": 1})
    wins.safety_limit_exposures.update({"A": 1, "B": 1})
    wins.games_attempted = 2
    wins.games_completed = 1
    wins.games_safety_limit = 1
    checkpoint = tmp_path / "mixed.pkl"

    rt._save_checkpoint(checkpoint, wins, None, None)

    payload = pickle.loads(checkpoint.read_bytes())
    assert payload["outcome_counts"] == {
        "games_attempted": 2,
        "games_completed": 1,
        "games_safety_limit": 1,
        "attempted_exposures": {"A": 2, "B": 2},
        "completed_exposures": {"A": 1, "B": 1},
        "safety_limit_exposures": {"A": 1, "B": 1},
    }


def test_run_tournament_metric_chunks_round_trip(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _setup_serial_run(monkeypatch)
    monkeypatch.setattr(rt, "_play_one_shuffle", _fake_play_one_shuffle, raising=True)

    checkpoint_path = tmp_path / "run" / "checkpoint.pkl"
    metrics_dir = tmp_path / "metrics"
    row_dir = tmp_path / "rows"

    config = rt.TournamentConfig(
        n_players=2, num_shuffles=3, desired_sec_per_chunk=1, ckpt_every_sec=9999
    )

    rt.run_tournament(
        config=config,
        global_seed=0,
        checkpoint_path=checkpoint_path,
        n_jobs=1,
        collect_metrics=True,
        row_output_directory=row_dir,
        metric_chunk_directory=metrics_dir,
    )

    chunk_files = sorted(metrics_dir.glob("metrics_*.parquet"))
    assert len(chunk_files) == 1

    metrics_manifest = metrics_dir / "metrics_manifest.jsonl"
    metric_records = list(manifest.iter_manifest(metrics_manifest))
    assert len(metric_records) == 1
    assert {record["path"] for record in metric_records} == {f.name for f in chunk_files}
    metric_record = metric_records[0]
    assert metric_record["process_block_index"] == 1
    assert metric_record["root_seed"] == 0
    assert metric_record["n_players"] == config.n_players
    assert metric_record["deterministic_batch_id"] == 0
    assert metric_record["shuffle_indices"] == [0, 1, 2]
    assert metric_record["shuffle_seeds"] == [0, 1, 2]
    assert metric_record["rng_scheme_version"] == rt.urandom.RNG_SCHEME_VERSION

    row_files = list(row_dir.glob("rows_*.parquet"))
    assert len(row_files) == config.num_shuffles
    row_records = list(manifest.iter_manifest(row_dir / "manifest.jsonl"))
    assert len(row_records) == config.num_shuffles
    assert {Path(record["path"]).name for record in row_records} == {f.name for f in row_files}
    assert all(record.get("rows") == 1 for record in row_records)
    assert {record["shuffle_seed"] for record in row_records} == {0, 1, 2}
    assert all(record["n_players"] == config.n_players for record in row_records)
    assert {record["shuffle_index"] for record in row_records} == {0, 1, 2}
    assert all(record["root_seed"] == 0 for record in row_records)
    assert all(record["deterministic_batch_id"] == 0 for record in row_records)
    assert all(
        record["rng_scheme_version"] == rt.urandom.RNG_SCHEME_VERSION for record in row_records
    )

    metrics_path = checkpoint_path.with_name("2p_metrics.parquet")
    table = pq.read_table(metrics_path)
    assert table.num_rows == len(rt.METRIC_LABELS) * 3
    metrics_rows = {
        (
            row["metric"],
            row["strategy"],
        ): (row["sum"], row["square_sum"])
        for row in table.to_pylist()
    }
    for seed in range(3):
        for label in rt.METRIC_LABELS:
            assert metrics_rows[(label, seed)] == (float(seed), float(seed * seed))


def test_run_tournament_checkpoint_cadence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _setup_serial_run(monkeypatch)
    monkeypatch.setattr(rt, "_play_one_shuffle", _fake_play_one_shuffle, raising=True)

    metrics_dir = tmp_path / "metrics"
    checkpoint_path = tmp_path / "ckpt.pkl"

    calls: list[tuple[Path, Counter[str], object, object]] = []

    def fake_save_checkpoint(path: Path, wins, sums, sqs, **kwargs):  # noqa: ANN001
        calls.append((Path(path), wins.copy(), sums, sqs))

    monkeypatch.setattr(rt, "_save_checkpoint", fake_save_checkpoint, raising=True)

    perf_state = {"value": -15.0}

    def fake_perf_counter():
        perf_state["value"] += 15.0
        return perf_state["value"]

    monkeypatch.setattr(rt.time, "perf_counter", fake_perf_counter, raising=True)
    monkeypatch.setattr(rt.time, "sleep", lambda *a, **k: None, raising=True)

    config = rt.TournamentConfig(n_players=2, desired_sec_per_chunk=1, ckpt_every_sec=10)

    rt.run_tournament(
        config=config,
        global_seed=0,
        checkpoint_path=checkpoint_path,
        n_jobs=1,
        collect_metrics=True,
        metric_chunk_directory=metrics_dir,
        num_shuffles=2,
    )

    assert len(calls) == 2  # in-loop checkpoint plus final flush
    mid_run_calls = calls[:-1]
    assert all(call[2] is None and call[3] is None for call in mid_run_calls)
    assert [sum(call[1].values()) for call in mid_run_calls] == [2]
    final_path, final_wins, final_sums, final_sq = calls[-1]
    assert final_path == checkpoint_path
    assert isinstance(final_wins, Counter)
    assert final_sums is not None and final_sq is not None


@pytest.mark.parametrize("directory_key", ["row_output_directory", "metric_chunk_directory"])
def test_direct_shard_only_recovery_requires_original_roster(tmp_path, directory_key):
    directory = tmp_path / "shards"
    first = [ThresholdStrategy(strategy_id=0), ThresholdStrategy(strategy_id=1, dice_threshold=1)]
    changed = [first[0], ThresholdStrategy(strategy_id=1, dice_threshold=5)]

    def run(roster, checkpoint):
        rt.run_tournament(
            config=rt.TournamentConfig(n_players=2, num_shuffles=1),
            strategies=roster,
            checkpoint_path=checkpoint,
            n_jobs=1,
            collect_metrics=True,
            **{directory_key: directory},
        )

    run(first, tmp_path / "first.pkl")
    evidence = {p: p.read_bytes() for p in directory.iterdir() if p.is_file()}
    assert any(p.suffix == ".parquet" for p in evidence)
    with pytest.raises(ValueError, match="Shard strategy roster differs"):
        run(changed, tmp_path / "new.pkl")
    assert not (tmp_path / "new.pkl").exists()
    assert all(path.read_bytes() == original for path, original in evidence.items())


def test_run_tournament_reuses_existing_metric_chunks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _setup_serial_run(monkeypatch)
    monkeypatch.setattr(rt, "_play_one_shuffle", _fake_play_one_shuffle, raising=True)

    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()

    pre_rows = [
        {
            "metric": label,
            "strategy": 99,
            "sum": 5.0,
            "square_sum": 25.0,
        }
        for label in rt.METRIC_LABELS
    ]
    existing_chunk = metrics_dir / "metrics_000001.parquet"
    pq.write_table(pa.Table.from_pylist(pre_rows), existing_chunk)

    checkpoint_path = tmp_path / "run" / "checkpoint.pkl"
    rt._save_checkpoint(checkpoint_path, Counter({99: 1}), None, None, meta=_mini_roster_meta())
    manifest.append_manifest_line(
        metrics_dir / "metrics_manifest.jsonl",
        {**_mini_roster_meta(), "path": existing_chunk.name, "chunk_index": 1, "n_players": 2},
        add_timestamp=False,
    )

    config = rt.TournamentConfig(n_players=2, desired_sec_per_chunk=1, ckpt_every_sec=9999)

    rt.run_tournament(
        config=config,
        global_seed=0,
        checkpoint_path=checkpoint_path,
        n_jobs=1,
        collect_metrics=True,
        metric_chunk_directory=metrics_dir,
        num_shuffles=1,
    )

    produced_chunks = sorted(metrics_dir.glob("metrics_*.parquet"))
    assert produced_chunks == [existing_chunk]

    metrics_path = checkpoint_path.with_name("2p_metrics.parquet")
    table = pq.read_table(metrics_path)
    rows = {(row["metric"], row["strategy"]): row for row in table.to_pylist()}
    for label in rt.METRIC_LABELS:
        assert rows[(label, 99)]["sum"] == 5.0
        assert rows[(label, 99)]["square_sum"] == 25.0

    rt.run_tournament(
        config=config,
        global_seed=0,
        checkpoint_path=checkpoint_path,
        n_jobs=1,
        collect_metrics=True,
        metric_chunk_directory=metrics_dir,
        num_shuffles=1,
        resume=False,
    )

    produced_chunks = sorted(metrics_dir.glob("metrics_*.parquet"))
    assert produced_chunks == [existing_chunk]

    table = pq.read_table(metrics_path)
    rows = {(row["metric"], row["strategy"]): row for row in table.to_pylist()}
    for label in rt.METRIC_LABELS:
        assert (label, 99) not in rows
        assert rows[(label, 0)]["sum"] == 0.0
        assert rows[(label, 0)]["square_sum"] == 0.0


def test_run_tournament_no_metrics_wins_only_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _setup_serial_run(monkeypatch)

    def fake_play_shuffle(task: rt.ShuffleTask) -> Counter[int | str]:
        return Counter({f"S{task.shuffle_seed}": 1})

    monkeypatch.setattr(rt, "_play_shuffle", fake_play_shuffle, raising=True)

    checkpoint_path = tmp_path / "checkpoint.pkl"
    config = rt.TournamentConfig(n_players=2, desired_sec_per_chunk=1, ckpt_every_sec=9999)

    calls: list[tuple[Path, Counter[str], object, object]] = []

    def fake_save_checkpoint(path: Path, wins, sums, sqs, **kwargs):  # noqa: ANN001
        calls.append((Path(path), wins.copy(), sums, sqs))

    monkeypatch.setattr(rt, "_save_checkpoint", fake_save_checkpoint, raising=True)

    debug_logs: list[tuple[str, dict[str, object] | None]] = []

    def fake_debug(msg: str, *args, **kwargs):
        debug_logs.append((msg, kwargs.get("extra")))

    monkeypatch.setattr(rt.LOGGER, "debug", fake_debug)

    rt.run_tournament(
        config=config,
        global_seed=0,
        checkpoint_path=checkpoint_path,
        n_jobs=1,
        collect_metrics=False,
        num_shuffles=2,
    )

    assert len(calls) == 1
    path, wins, sums, sqs = calls[0]
    assert path == checkpoint_path
    assert wins == Counter({"S0": 1, "S1": 1})
    assert sums is None and sqs is None

    chunk_debugs = [extra for msg, extra in debug_logs if msg == "Chunk processed"]
    assert len(chunk_debugs) == 1
    for idx, extra in enumerate(chunk_debugs, start=1):
        assert extra is not None
        assert extra["chunk_index"] == idx
        assert extra["wins"] == 2


def test_run_tournament_metrics_chunk_execution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _setup_serial_run(monkeypatch)
    monkeypatch.setattr(rt, "_play_one_shuffle", _fake_play_one_shuffle, raising=True)

    chunk_calls: list[list[int]] = []

    def fake_process_map(func, iterable, *, initializer=None, initargs=(), **kwargs):
        if initializer is not None:
            initializer(*initargs)
        for item in iterable:
            chunk_calls.append([task.shuffle_seed for task in item[1]])
            yield func(item)

    monkeypatch.setattr(rt.parallel, "process_map", fake_process_map)
    monkeypatch.setattr(rt, "_measure_throughput", lambda sample_strategies: 6.0, raising=True)

    config = rt.TournamentConfig(
        n_players=2,
        desired_sec_per_chunk=1,
        ckpt_every_sec=9999,
        deterministic_batch_size=2,
    )
    rt.run_tournament(
        config=config,
        global_seed=0,
        checkpoint_path=tmp_path / "checkpoint.pkl",
        n_jobs=1,
        collect_metrics=True,
        num_shuffles=5,
    )

    assert chunk_calls == [[0, 1], [2, 3], [4]]


def test_run_tournament_resume_preserves_original_chunk_boundaries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _setup_serial_run(monkeypatch)
    monkeypatch.setattr(rt, "_play_one_shuffle", _fake_play_one_shuffle, raising=True)
    monkeypatch.setattr(rt, "_measure_throughput", lambda sample_strategies: 6.0, raising=True)

    chunk_calls: list[tuple[int, list[int]]] = []

    def fake_process_map(func, iterable, *, initializer=None, initargs=(), **kwargs):
        if initializer is not None:
            initializer(*initargs)
        for item in iterable:
            chunk_calls.append((item[0], [task.shuffle_seed for task in item[1]]))
            yield func(item)

    monkeypatch.setattr(rt.parallel, "process_map", fake_process_map)

    checkpoint_path = tmp_path / "checkpoint.pkl"
    rt._save_checkpoint(checkpoint_path, Counter(), None, None, meta=_mini_roster_meta())

    row_dir = tmp_path / "rows"
    for seed in (0, 2, 3):
        _write_row_shard(row_dir, seed)

    config = rt.TournamentConfig(
        n_players=2,
        desired_sec_per_chunk=1,
        ckpt_every_sec=9999,
        deterministic_batch_size=2,
    )
    rt.run_tournament(
        config=config,
        global_seed=0,
        checkpoint_path=checkpoint_path,
        n_jobs=1,
        collect_metrics=True,
        row_output_directory=row_dir,
        num_shuffles=5,
    )

    assert chunk_calls == [(1, [1]), (3, [4])]

    payload = pickle.loads(checkpoint_path.read_bytes())
    assert payload["win_totals"] == Counter({0: 1, 1: 1, 2: 1, 3: 1, 4: 1})


def test_run_tournament_resume_recovers_win_totals_from_metric_chunks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _setup_serial_run(monkeypatch)
    monkeypatch.setattr(rt, "_play_one_shuffle", _fake_play_one_shuffle, raising=True)
    monkeypatch.setattr(rt, "_measure_throughput", lambda sample_strategies: 2.0, raising=True)

    checkpoint_path = tmp_path / "checkpoint.pkl"
    rt._save_checkpoint(checkpoint_path, Counter(), None, None, meta=_mini_roster_meta())

    metrics_dir = tmp_path / "metrics"
    _write_metric_chunk(metrics_dir, chunk_index=1, strategy=0)

    config = rt.TournamentConfig(
        n_players=2,
        desired_sec_per_chunk=1,
        ckpt_every_sec=9999,
        deterministic_batch_size=1,
    )
    rt.run_tournament(
        config=config,
        global_seed=0,
        checkpoint_path=checkpoint_path,
        n_jobs=1,
        collect_metrics=True,
        metric_chunk_directory=metrics_dir,
        num_shuffles=2,
    )

    payload = pickle.loads(checkpoint_path.read_bytes())
    assert payload["win_totals"] == Counter({0: 1, 1: 1})
    assert payload["metric_sums"]["winning_score"][0] == pytest.approx(0.0)
    assert payload["metric_sums"]["winning_score"][1] == pytest.approx(1.0)


def test_run_tournament_metrics_resume_uses_metric_sq_sums_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _setup_serial_run(monkeypatch)
    monkeypatch.setattr(rt, "_play_one_shuffle", _fake_play_one_shuffle, raising=True)

    checkpoint_path = tmp_path / "checkpoint.pkl"
    metric_sums = {label: {"1": 10.0} for label in rt.METRIC_LABELS}
    metric_sq_sums = {label: {"1": 100.0} for label in rt.METRIC_LABELS}
    checkpoint_path.write_bytes(
        pickle.dumps(
            {
                "meta": _mini_roster_meta(),
                "win_totals": {"1": 2},
                "metric_sums": metric_sums,
                "metric_sq_sums": metric_sq_sums,
            }
        )
    )

    cfg = rt.TournamentConfig(n_players=2, desired_sec_per_chunk=1, ckpt_every_sec=9999)
    rt.run_tournament(
        config=cfg,
        global_seed=0,
        checkpoint_path=checkpoint_path,
        n_jobs=1,
        collect_metrics=True,
        num_shuffles=1,
    )

    payload = pickle.loads(checkpoint_path.read_bytes())
    assert sum(payload["win_totals"].values()) == 3
    assert payload["metric_sums"]["winning_score"][1] == pytest.approx(10.0)
    assert payload["metric_square_sums"]["winning_score"][1] == pytest.approx(100.0)


def test_run_tournament_metrics_corrupt_checkpoint_payload_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _setup_serial_run(monkeypatch)
    monkeypatch.setattr(rt, "_play_one_shuffle", _fake_play_one_shuffle, raising=True)

    checkpoint_path = tmp_path / "checkpoint.pkl"
    checkpoint_path.write_bytes(
        pickle.dumps(
            {
                "meta": _mini_roster_meta(),
                "win_totals": {"0": 1},
                "metric_sums": ["bad"],
                "metric_square_sums": {label: {"0": 1.0} for label in rt.METRIC_LABELS},
            }
        )
    )

    cfg = rt.TournamentConfig(n_players=2, desired_sec_per_chunk=1, ckpt_every_sec=9999)
    with pytest.raises(AttributeError):
        rt.run_tournament(
            config=cfg,
            global_seed=0,
            checkpoint_path=checkpoint_path,
            n_jobs=1,
            collect_metrics=True,
            num_shuffles=1,
        )
