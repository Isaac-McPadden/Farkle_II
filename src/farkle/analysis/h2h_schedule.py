"""Power-plan and execute immutable H2H pair/root/order blocks."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.signal import fftconvolve
from scipy.stats import binom, nchypergeom_fisher, norm
from threadpoolctl import threadpool_limits

from farkle.analysis.h2h_authorization import H2HAuthorizationRequired, resolve_cap_authorization
from farkle.config import AppConfig, ArtifactScope
from farkle.orchestration.profile_metadata import resolved_profile_metadata
from farkle.protocols import H2H_SEAT1_ADVANTAGE_SCENARIOS
from farkle.simulation.game_profile import GameProfile
from farkle.simulation.simulation import PlayerRngCoordinates, _play_game
from farkle.simulation.strategies import parse_strategy_identifier
from farkle.utils.artifact_contract import (
    ArtifactContractError,
    H2HMethodContract,
    make_artifact_sidecar,
    sha256_file,
    sidecar_path,
    validate_artifact_sidecar,
)
from farkle.utils.artifacts import (
    read_json_artifact,
    write_json_artifact_atomic,
    write_parquet_artifact_atomic,
)
from farkle.utils.authenticated_contract import (
    AuthenticatedContractError,
    CodeIdentity,
    SourceArtifactIdentity,
    load_authenticated_sidecar,
    producer_code_identity,
)
from farkle.utils.frozen_h2h import (
    BUILTIN_ENGINE,
    SYNTHETIC_ENGINE,
    authenticated_strategy_design,
    canonical_strategy_mapping,
    frozen_family_inputs,
)
from farkle.utils.parallel import (
    apply_native_thread_limits,
    is_process_pool_worker,
    make_process_tree_memory_guard,
    process_map,
    resolve_mp_context,
    resolve_stage_parallel_policy,
)
from farkle.utils.random import RNG_SCHEME_VERSION, RandomPurpose, coordinate_seed
from farkle.utils.schema_helpers import OUTCOME_SCHEMA_VERSION
from farkle.utils.scientific_invocation import stage_action
from farkle.utils.stage_completion import (
    CompletionState,
    stage_done_path,
    stage_is_up_to_date,
    write_stage_done,
)
from farkle.utils.strategy_ids import canonical_strategy_ids, require_strategy_id_field
from farkle.utils.telemetry import current_supervisor_recorder, current_supervisor_scope

SCORE_TEST_ID: Final = "independent_two_proportion_score_v1"
POWER_METHOD_ID: Final = "conditional_exact_power_first_crossing_v2"
H2H_METHOD_VERSION: Final = 2
H2H_CONDITIONING: Final = (
    'formal inference conditions on termination_status == "completed"; '
    "safety-limit attempts are retained separately"
)
DEFAULT_H2H_CHECKPOINT_ATTEMPT_LIMIT: Final = 5_000
_EXECUTION_STATE_CHECKPOINT_BLOCKS: Final = 100
_TERMINAL_BLOCK_STATUSES: Final = {"complete", "unresolved_nonviable"}

# The immutable strategy table is deliberately initialized once per child.  A
# block is a semantic RNG coordinate, so caching this parsed input changes
# neither the game schedule nor a resumed attempt prefix.
_H2H_WORKER_MANIFEST: pd.DataFrame | None = None
_H2H_WORKER_PROFILE: GameProfile | None = None
_H2H_WORKER_MANIFEST_PATH: Path | None = None
_H2H_WORKER_INITIALIZATION_SECONDS = 0.0
_H2H_WORKER_INITIALIZER_REPORT_PENDING = False


class _CompletedPairProgress:
    """Track telemetry from authenticated or newly committed terminal blocks."""

    def __init__(self, blocks_per_pair: Mapping[int, int]) -> None:
        self.completed_pairs = 0
        self._blocks_per_pair = blocks_per_pair
        self._terminal_block_ids: set[str] = set()
        self._terminal_blocks_by_pair: dict[int, int] = {}

    def record_terminal(self, block: Mapping[str, Any]) -> None:
        block_id = str(block["block_id"])
        if block_id in self._terminal_block_ids:
            return
        self._terminal_block_ids.add(block_id)
        pair_id = int(block["pair_id"])
        terminal_count = self._terminal_blocks_by_pair.get(pair_id, 0) + 1
        self._terminal_blocks_by_pair[pair_id] = terminal_count
        if terminal_count == self._blocks_per_pair[pair_id]:
            self.completed_pairs += 1


@dataclass(frozen=True, slots=True)
class H2HChunkPlan:
    """One deterministic attempt-prefix extension for an H2H block."""

    attempt_index_start: int
    attempt_index_stop_exclusive: int
    attempt_count: int
    completed_games_remaining: int
    reaches_attempt_cap: bool


def plan_h2h_chunk(
    block: Mapping[str, Any],
    *,
    max_attempts_per_checkpoint: int = DEFAULT_H2H_CHECKPOINT_ATTEMPT_LIMIT,
) -> H2HChunkPlan:
    """Plan the next cap-bounded durable attempt-prefix extension.

    The upper bound is an execution-only recovery control.  It never enters a
    statistical identity: block coordinates, the completed-game target, and
    the frozen maximum-attempt cap remain owned by the immutable schedule.
    """

    if max_attempts_per_checkpoint < 1:
        raise ValueError("max_attempts_per_checkpoint must be positive")
    attempted = int(block.get("games_attempted", 0))
    completed = int(block.get("games_completed", 0))
    target = int(block["n_completed_required"])
    maximum = int(block["max_attempts"])
    if not 0 <= completed <= target or not completed <= attempted <= maximum:
        raise ValueError("H2H block has impossible attempt/completion progress")
    if completed >= target or attempted >= maximum:
        return H2HChunkPlan(
            attempt_index_start=attempted,
            attempt_index_stop_exclusive=attempted,
            attempt_count=0,
            completed_games_remaining=max(0, target - completed),
            reaches_attempt_cap=attempted >= maximum,
        )
    stop = min(maximum, attempted + max_attempts_per_checkpoint)
    return H2HChunkPlan(
        attempt_index_start=attempted,
        attempt_index_stop_exclusive=stop,
        attempt_count=stop - attempted,
        completed_games_remaining=target - completed,
        reaches_attempt_cap=stop == maximum,
    )


def h2h_method_contract(
    cfg: AppConfig,
    operation: str,
    *,
    family_hash: str | None = None,
    schedule_hash: str | None = None,
) -> H2HMethodContract:
    """Return the explicit method-v2 identity for an H2H artifact."""

    parameters: dict[str, Any] = {
        "h2h_method_version": H2H_METHOD_VERSION,
        "outcome_schema_version": OUTCOME_SCHEMA_VERSION,
        "rng_scheme_version": RNG_SCHEME_VERSION,
        "completed_game_target": True,
        "safety_limit_inference_policy": "exclude",
        "max_attempt_multiplier": float(cfg.head2head.max_attempt_multiplier),
        "min_candidate_completion_rate": float(cfg.head2head.min_candidate_completion_rate),
        "family_hash": family_hash,
        "schedule_hash": schedule_hash,
    }
    if cfg._game_profile_sha256 is not None:
        parameters["game_profile_sha256"] = cfg._game_profile_sha256
    return {
        "kind": "h2h",
        "procedure": operation,
        "parameters": parameters,
    }


@dataclass(frozen=True)
class H2HScheduleArtifacts:
    """Immutable power plan and block manifest plus mutable authorization status."""

    power_plan: Path
    block_manifest: Path
    planning_state: CompletionState
    execution_blocked: bool


@dataclass(frozen=True)
class H2HExecutionArtifacts:
    """Completed block checkpoints and their row-preserving union."""

    execution_state: Path
    order_counts: Path
    block_paths: tuple[Path, ...]


def independent_score_planning_power(
    games_per_order: int,
    q_ab: float,
    q_ba: float,
    alpha: float,
) -> float:
    """Return deterministic large-sample power for the two-sided score procedure."""

    if games_per_order < 1:
        raise ValueError("games_per_order must be positive")
    if not 0.0 < q_ab < 1.0 or not 0.0 < q_ba < 1.0:
        raise ValueError("planning probabilities must be strictly between zero and one")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one")
    common = 0.5 * (q_ab + q_ba)
    null_sd = math.sqrt(2.0 * common * (1.0 - common) / games_per_order)
    alternative_sd = math.sqrt((q_ab * (1.0 - q_ab) + q_ba * (1.0 - q_ba)) / games_per_order)
    critical_difference = float(norm.ppf(1.0 - alpha / 2.0)) * null_sd
    difference = q_ab - q_ba
    upper = float(norm.sf((critical_difference - difference) / alternative_sd))
    lower = float(norm.cdf((-critical_difference - difference) / alternative_sd))
    return min(1.0, max(0.0, upper + lower))


@lru_cache(maxsize=32)
def _score_critical_value(alpha: float) -> float:
    return float(norm.isf(alpha / 2.0))


def _score_rejects(count1: int, nobs: int, count2: int, alpha: float) -> bool:
    """Apply the same two-sided score rejection rule used by H2H inference."""

    total = count1 + count2
    common = total / (2.0 * nobs)
    difference = (count1 - count2) / nobs
    variance = common * (1.0 - common) * (2.0 / nobs)
    if variance > 0.0:
        statistic = difference / math.sqrt(variance)
        return abs(statistic) > _score_critical_value(alpha)
    return difference != 0.0


def _rejection_boundaries(total: int, nobs: int, alpha: float) -> tuple[int, int]:
    """Return the largest lower and smallest upper rejecting allocations."""

    support_low = max(0, total - nobs)
    support_high = min(nobs, total)
    if support_low > support_high or total in {0, 2 * nobs}:
        return support_low - 1, support_high + 1
    common = total / (2.0 * nobs)
    critical = _score_critical_value(alpha)
    threshold = nobs * critical * math.sqrt(common * (1.0 - common) * (2.0 / nobs))
    lower = min(support_high, math.ceil((total - threshold) / 2.0) - 1)
    upper = max(support_low, math.floor((total + threshold) / 2.0) + 1)
    while lower >= support_low and not _score_rejects(lower, nobs, total - lower, alpha):
        lower -= 1
    while lower + 1 <= support_high and _score_rejects(lower + 1, nobs, total - lower - 1, alpha):
        lower += 1
    while upper <= support_high and not _score_rejects(upper, nobs, total - upper, alpha):
        upper += 1
    while upper - 1 >= support_low and _score_rejects(upper - 1, nobs, total - upper + 1, alpha):
        upper -= 1
    return lower, upper


def _fixed_first_count_boundaries(count1: int, nobs: int, alpha: float) -> tuple[int, int]:
    """Return rejecting lower and upper second-sample count boundaries."""

    lower = -1
    if count1 > 0 and _score_rejects(count1, nobs, 0, alpha):
        left = 0
        right = count1
        while left + 1 < right:
            midpoint = (left + right) // 2
            if _score_rejects(count1, nobs, midpoint, alpha):
                left = midpoint
            else:
                right = midpoint
        lower = left
    upper = nobs + 1
    if count1 < nobs and _score_rejects(count1, nobs, nobs, alpha):
        left = count1
        right = nobs
        while left + 1 < right:
            midpoint = (left + right) // 2
            if _score_rejects(count1, nobs, midpoint, alpha):
                right = midpoint
            else:
                left = midpoint
        upper = right
    return lower, upper


def _fixed_first_count_boundary_arrays(
    nobs: int,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact rejecting count boundaries for every first-sample count."""

    count1 = np.arange(nobs + 1, dtype=np.float64)
    critical_squared = _score_critical_value(alpha) ** 2
    quadratic = 2.0 * nobs + critical_squared
    linear = -4.0 * nobs * count1 - 2.0 * critical_squared * (nobs - count1)
    constant = quadratic * count1 * count1 - 2.0 * critical_squared * nobs * count1
    discriminant = np.maximum(linear * linear - 4.0 * quadratic * constant, 0.0)
    root_distance = np.sqrt(discriminant)
    lower_root = (-linear - root_distance) / (2.0 * quadratic)
    upper_root = (-linear + root_distance) / (2.0 * quadratic)

    # Rejection is strict (|z| > critical), hence the ceil/floor treatment
    # when a quadratic root is itself an integer count.
    lower = np.clip(np.ceil(lower_root).astype(np.int64) - 1, -1, nobs)
    upper = np.clip(np.floor(upper_root).astype(np.int64) + 1, 0, nobs + 1)
    lower[count1 == 0] = -1
    upper[count1 == nobs] = nobs + 1
    return lower, upper


def _conditional_fisher_power(
    total_pmf: np.ndarray,
    nobs: int,
    q_ab: float,
    q_ba: float,
    alpha: float,
) -> float:
    """Sum score-rejection tails under the conditional Fisher allocation law."""

    totals = np.arange(2 * nobs + 1, dtype=np.int64)
    lower = np.empty_like(totals)
    upper = np.empty_like(totals)
    for index, total in enumerate(totals.tolist()):
        lower[index], upper[index] = _rejection_boundaries(total, nobs, alpha)
    odds = (q_ab / (1.0 - q_ab)) / (q_ba / (1.0 - q_ba))
    conditional_rejection = np.nan_to_num(
        nchypergeom_fisher.cdf(lower, 2 * nobs, nobs, totals, odds)
        + nchypergeom_fisher.sf(upper - 1, 2 * nobs, nobs, totals, odds),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    return float(np.dot(total_pmf, np.clip(conditional_rejection, 0.0, 1.0)))


@lru_cache(maxsize=512)
def implemented_score_test_power(
    games_per_order: int,
    q_ab: float,
    q_ba: float,
    alpha: float,
) -> float:
    """Calculate power of the implemented score rejection rule deterministically."""

    if games_per_order < 1:
        raise ValueError("games_per_order must be positive")
    if not 0.0 < q_ab < 1.0 or not 0.0 < q_ba < 1.0:
        raise ValueError("planning probabilities must be strictly between zero and one")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one")
    nobs = int(games_per_order)
    support = np.arange(nobs + 1, dtype=np.int64)
    first_pmf = binom.pmf(support, nobs, q_ab)
    lower, upper = _fixed_first_count_boundary_arrays(nobs, alpha)
    rejection_given_first = binom.cdf(lower, nobs, q_ba) + binom.sf(
        upper - 1,
        nobs,
        q_ba,
    )
    power = float(np.dot(first_pmf, rejection_given_first))
    if nobs <= 64:
        second_pmf = binom.pmf(support, nobs, q_ba)
        total_pmf = np.maximum(fftconvolve(first_pmf, second_pmf), 0.0)
        total_mass = float(total_pmf.sum())
        if not math.isfinite(total_mass) or total_mass <= 0.0:
            raise RuntimeError("score-test power calculation produced invalid probability mass")
        total_pmf /= total_mass
        conditional_power = _conditional_fisher_power(total_pmf, nobs, q_ab, q_ba, alpha)
        if not math.isclose(power, conditional_power, rel_tol=1e-11, abs_tol=1e-13):
            raise RuntimeError("conditional Fisher and joint-binomial power sums disagree")
    return min(1.0, max(0.0, power))


def _scenario_probabilities(effect: float, seat1_advantage: float) -> tuple[float, float]:
    """Map the reported half-difference and common seat effect to order probabilities."""

    q_ab = 0.5 + seat1_advantage + effect
    q_ba = 0.5 + seat1_advantage - effect
    if not 0.0 < q_ba < q_ab < 1.0:
        raise ValueError(
            "head-to-head effect and seat-advantage scenario produce invalid probabilities: "
            f"q_ab={q_ab}, q_ba={q_ba}"
        )
    return q_ab, q_ba


def _worst_scenario_power(
    *,
    games_per_root_order_block: int,
    root_count: int,
    effect: float,
    scenarios: tuple[float, ...],
    alpha_per_pair: float,
) -> float:
    games_per_order = games_per_root_order_block * root_count
    return min(
        implemented_score_test_power(
            games_per_order,
            *_scenario_probabilities(effect, advantage),
            alpha_per_pair,
        )
        for advantage in scenarios
    )


def _minimum_block_games(
    *,
    root_count: int,
    effect: float,
    scenarios: tuple[float, ...],
    alpha_per_pair: float,
    target_power: float,
) -> int:
    """Find the smallest equal root/order block size satisfying worst-case power."""

    # Exact discrete score-test power is not globally monotone in sample size.
    # Scan every admitted positive integer block size so the returned value is
    # the true first crossing, not merely a crossing whose predecessor fails.
    block_games = 1
    while block_games <= 2**50:
        if (
            _worst_scenario_power(
                games_per_root_order_block=block_games,
                root_count=root_count,
                effect=effect,
                scenarios=scenarios,
                alpha_per_pair=alpha_per_pair,
            )
            >= target_power
        ):
            return block_games
        block_games += 1
    raise RuntimeError("H2H exact power search failed to find a finite allocation")


def _load_frozen_family(cfg: AppConfig) -> dict[str, Any]:
    manifest_path = cfg.h2h_candidate_family_manifest_path()
    membership_path = cfg.h2h_candidate_family_path()
    for path in (manifest_path, membership_path):
        validate_artifact_sidecar(
            path,
            expected={
                "scope": ArtifactScope.H2H_2P.value,
                "operation": "candidate_family_freeze",
            },
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    membership_schema = pq.read_schema(membership_path)
    require_strategy_id_field(membership_schema, "strategy", context=str(membership_path))
    candidates = manifest.get("candidates")
    family_hash = manifest.get("family_hash")
    if not isinstance(candidates, list) or len(candidates) < 2:
        raise ValueError("frozen candidate manifest must contain at least two candidates")
    if not isinstance(family_hash, str) or len(family_hash) != 64:
        raise ValueError("frozen candidate manifest has an invalid family hash")
    remaining = {int(candidate) for candidate in candidates}
    if len(remaining) != len(candidates):
        raise ValueError("frozen candidate manifest repeats a strategy")
    for batch in pq.ParquetFile(membership_path).iter_batches(
        columns=["family_hash", "final_family", "strategy"], batch_size=8192
    ):
        membership = batch.to_pandas()
        if not membership["family_hash"].astype(str).eq(family_hash).all():
            raise ValueError("candidate membership rows disagree with the frozen family hash")
        for strategy in membership.loc[membership["final_family"].astype(bool), "strategy"]:
            if int(strategy) not in remaining:
                raise ValueError("candidate manifest and membership artifact disagree")
            remaining.remove(int(strategy))
    if remaining:
        raise ValueError("candidate manifest and membership artifact disagree")
    return manifest


def _roots_from_manifest(manifest: Mapping[str, Any]) -> tuple[int, ...]:
    raw = manifest.get("root_seeds")
    if not isinstance(raw, list) or len(raw) not in {1, 2}:
        raise ValueError("candidate manifest must declare one or two root seeds")
    roots = tuple(int(value) for value in raw)
    if len(set(roots)) != len(roots):
        raise ValueError("candidate manifest root seeds must be distinct")
    return roots


def _configured_roots(cfg: AppConfig) -> tuple[int, ...]:
    if cfg.sim.seed_list is not None:
        return tuple(int(value) for value in cfg.sim.seed_list)
    return (int(cfg.sim.seed),)


def _power_grid(
    cfg: AppConfig,
    *,
    block_games: int,
    roots: tuple[int, ...],
    alpha_per_pair: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    games_per_order = block_games * len(roots)
    for effect in cfg.head2head.sensitivity_deltas:
        for advantage in H2H_SEAT1_ADVANTAGE_SCENARIOS:
            q_ab, q_ba = _scenario_probabilities(float(effect), float(advantage))
            rows.append(
                {
                    "reported_effect": float(effect),
                    "seat1_advantage": float(advantage),
                    "q_ab": q_ab,
                    "q_ba": q_ba,
                    "games_per_order": games_per_order,
                    "power_conditioning": "exact_completed_games_per_order_achieved",
                    "achieved_power": implemented_score_test_power(
                        games_per_order,
                        q_ab,
                        q_ba,
                        alpha_per_pair,
                    ),
                }
            )
    return rows


def _schedule_hash(
    *,
    family_hash: str,
    roots: tuple[int, ...],
    effect: float,
    family_alpha: float,
    alpha_per_pair: float,
    target_power: float,
    scenarios: tuple[float, ...],
    block_games: int,
    max_attempt_multiplier: float,
    min_candidate_completion_rate: float,
    game_profile_sha256: str | None,
    frozen_design: Mapping[str, Any] | None = None,
) -> str:
    """Hash the immutable statistical schedule contract, excluding operational caps."""

    contract = {
        "family_hash": family_hash,
        "root_seeds": list(roots),
        "seat_orders": [0, 1],
        "target_effect": effect,
        "family_alpha": family_alpha,
        "alpha_per_pair": alpha_per_pair,
        "target_power": target_power,
        "seat1_advantage_scenarios": list(scenarios),
        "n_completed_required_per_root_order_block": block_games,
        "max_attempt_multiplier": max_attempt_multiplier,
        "max_attempts_per_root_order_block": math.ceil(max_attempt_multiplier * block_games),
        "min_candidate_completion_rate": min_candidate_completion_rate,
        "rng_scheme_version": RNG_SCHEME_VERSION,
        "outcome_schema_version": OUTCOME_SCHEMA_VERSION,
        "h2h_method_version": H2H_METHOD_VERSION,
        "rng_purpose_namespace": int(RandomPurpose.H2H_GAME),
        "score_test_id": SCORE_TEST_ID,
        "power_method_id": POWER_METHOD_ID,
    }
    if frozen_design is not None:
        contract["frozen_design"] = dict(frozen_design)
    if game_profile_sha256 is not None:
        contract["game_profile_sha256"] = game_profile_sha256
    encoded = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _block_id(schedule_hash: str, pair_id: int, root_seed: int, order: int) -> str:
    value = f"{schedule_hash}:{pair_id}:{root_seed}:{order}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()[:24]


def _schedule_rows(
    *,
    candidates: list[int],
    family_hash: str,
    schedule_hash: str,
    roots: tuple[int, ...],
    block_games: int,
    max_attempt_multiplier: float,
    alpha_per_pair: float,
    target_power: float,
    worst_power: float,
    game_profile_sha256: str | None,
) -> Iterator[dict[str, Any]]:
    max_attempts = math.ceil(max_attempt_multiplier * block_games)
    for pair_id, (strategy_a, strategy_b) in enumerate(combinations(sorted(candidates), 2)):
        for root_index, root_seed in enumerate(roots):
            for order in (0, 1):
                seat1 = strategy_a if order == 0 else strategy_b
                seat2 = strategy_b if order == 0 else strategy_a
                row = {
                    "family_hash": family_hash,
                    "schedule_hash": schedule_hash,
                    "pair_id": pair_id,
                    "strategy_a": strategy_a,
                    "strategy_b": strategy_b,
                    "root_seed": root_seed,
                    "root_index": root_index,
                    "order": order,
                    "order_label": "a_b" if order == 0 else "b_a",
                    "seat1_strategy": seat1,
                    "seat2_strategy": seat2,
                    "n_completed_required": block_games,
                    "max_attempts": max_attempts,
                    "max_attempt_multiplier": max_attempt_multiplier,
                    "attempt_index_start": 0,
                    "attempt_index_stop_exclusive": max_attempts,
                    "rng_scheme_version": RNG_SCHEME_VERSION,
                    "outcome_schema_version": OUTCOME_SCHEMA_VERSION,
                    "h2h_method_version": H2H_METHOD_VERSION,
                    "rng_purpose_namespace": int(RandomPurpose.H2H_GAME),
                    "score_test_id": SCORE_TEST_ID,
                    "alpha_per_pair": alpha_per_pair,
                    "target_power": target_power,
                    "worst_scenario_achieved_power": worst_power,
                    "power_conditioning": ("conditional_on_achieving_exact_completed_game_support"),
                    "block_id": _block_id(schedule_hash, pair_id, root_seed, order),
                }
                if game_profile_sha256 is not None:
                    row["game_profile_sha256"] = game_profile_sha256
                yield row


def _configured_schedule_hash(
    cfg: AppConfig,
    family_hash: str,
    roots: tuple[int, ...],
    alpha_per_pair: float,
    block_games: int,
    design: Mapping[str, Any],
) -> str:
    return _schedule_hash(
        frozen_design=design,
        family_hash=family_hash,
        roots=roots,
        effect=cfg.head2head.practical_delta,
        family_alpha=cfg.head2head.family_alpha,
        alpha_per_pair=alpha_per_pair,
        target_power=cfg.head2head.target_power,
        scenarios=tuple(float(value) for value in H2H_SEAT1_ADVANTAGE_SCENARIOS),
        block_games=block_games,
        max_attempt_multiplier=float(cfg.head2head.max_attempt_multiplier),
        min_candidate_completion_rate=float(cfg.head2head.min_candidate_completion_rate),
        game_profile_sha256=cfg._game_profile_sha256,
    )


def _planning_sidecar_common(
    *,
    sources: list[Path],
    roots: tuple[int, ...],
) -> dict[str, Any]:
    return {
        "producer": "h2h_schedule",
        "scope": ArtifactScope.H2H_2P,
        "source_scope": ArtifactScope.H2H_2P,
        "baseline": "equal_seat_order_rates",
        "weighted_quantity": "seat_adjusted_h2h_effect",
        "support_count_role": "completed_games_per_root_order_block",
        "uncertainty_method": SCORE_TEST_ID,
        "replication_unit": "independent_h2h_game",
        "conditioning": H2H_CONDITIONING,
        "source_artifacts": sources,
        "player_counts": [2],
        "required_player_counts": [2],
        "missing_cell_policy": "fail",
        "seed_scope": "both_roots_combined" if len(roots) == 2 else "single_root",
    }


def plan_h2h_schedule(cfg: AppConfig, *, force: bool = False) -> H2HScheduleArtifacts:
    """Publish a scientific plan for the built-in game engine."""
    return _plan_h2h_schedule(cfg, force=force, engine=BUILTIN_ENGINE)


@stage_action("h2h_power", also=("h2h_execute",))
def _plan_h2h_schedule(cfg: AppConfig, *, force: bool, engine: str) -> H2HScheduleArtifacts:
    """Evaluate planning methods under their declared numerical context."""
    threads = (
        cfg.resources.native_threads_per_worker
        if cfg.resource_limiter_mode.value == "enabled"
        else None
    )
    with threadpool_limits(limits=threads):
        return _publish_h2h_schedule(cfg, force=force, engine=engine)


def _publish_h2h_schedule(cfg: AppConfig, *, force: bool, engine: str) -> H2HScheduleArtifacts:
    """Power-size and freeze equal pair/root/order simulation blocks."""

    if (
        not math.isfinite(cfg.head2head.max_attempt_multiplier)
        or cfg.head2head.max_attempt_multiplier < 1.0
    ):
        raise ValueError("head2head.max_attempt_multiplier must be finite and at least 1")
    if not 0.0 <= cfg.head2head.min_candidate_completion_rate <= 1.0:
        raise ValueError("head2head.min_candidate_completion_rate must be between 0 and 1")
    frozen_family_inputs(cfg)
    family = _load_frozen_family(cfg)
    candidates = [int(value) for value in family["candidates"]]
    family_hash = str(family["family_hash"])
    roots = _roots_from_manifest(family)
    if roots != _configured_roots(cfg):
        raise ValueError(
            "frozen candidate-family roots do not match the active configuration: "
            f"{roots} != {_configured_roots(cfg)}"
        )
    if len(roots) == 1 and not cfg.head2head.allow_single_root:
        raise ValueError("single-root H2H is disabled by head2head.allow_single_root")
    design = authenticated_strategy_design(cfg, candidates, engine=engine)
    pair_count = len(candidates) * (len(candidates) - 1) // 2
    alpha_per_pair = cfg.head2head.family_alpha / pair_count
    scenarios = tuple(float(value) for value in H2H_SEAT1_ADVANTAGE_SCENARIOS)
    block_games = _minimum_block_games(
        root_count=len(roots),
        effect=cfg.head2head.practical_delta,
        scenarios=scenarios,
        alpha_per_pair=alpha_per_pair,
        target_power=cfg.head2head.target_power,
    )
    worst_power = _worst_scenario_power(
        games_per_root_order_block=block_games,
        root_count=len(roots),
        effect=cfg.head2head.practical_delta,
        scenarios=scenarios,
        alpha_per_pair=alpha_per_pair,
    )
    previous_power = (
        _worst_scenario_power(
            games_per_root_order_block=block_games - 1,
            root_count=len(roots),
            effect=cfg.head2head.practical_delta,
            scenarios=scenarios,
            alpha_per_pair=alpha_per_pair,
        )
        if block_games > 1
        else 0.0
    )
    games_per_pair = block_games * len(roots) * 2
    total_completed_required = games_per_pair * pair_count
    max_attempt_multiplier = float(cfg.head2head.max_attempt_multiplier)
    max_attempts_per_block = math.ceil(max_attempt_multiplier * block_games)
    maximum_total_attempts = max_attempts_per_block * len(roots) * 2 * pair_count
    schedule_hash = _configured_schedule_hash(
        cfg, family_hash, roots, alpha_per_pair, block_games, design
    )
    total_blocks = pair_count * len(roots) * 2
    cap = cfg.head2head.total_game_cap
    blocked = cap is not None and maximum_total_attempts > cap
    planning_state = CompletionState.COMPLETE_VALID
    power_grid = _power_grid(
        cfg,
        block_games=block_games,
        roots=roots,
        alpha_per_pair=alpha_per_pair,
    )
    plan: dict[str, Any] = {
        "frozen_design": design,
        "family_hash": family_hash,
        "schedule_hash": schedule_hash,
        "candidate_count": len(candidates),
        "unordered_pair_count": pair_count,
        "root_seeds": list(roots),
        "single_root_execution": len(roots) == 1,
        "score_test_id": SCORE_TEST_ID,
        "power_method_id": POWER_METHOD_ID,
        "test_direction": "two_sided",
        "final_multiplicity_method": "holm",
        "planning_multiplicity_method": "bonferroni",
        "family_alpha": cfg.head2head.family_alpha,
        "alpha_per_pair": alpha_per_pair,
        "target_power": cfg.head2head.target_power,
        "power_conditioning": (
            "conditional_on_achieving_n_completed_required_in_every_pair_root_order_cell"
        ),
        "target_effect": cfg.head2head.practical_delta,
        "n_completed_required_per_root_order_block": block_games,
        "n_completed_required_per_order_across_roots": block_games * len(roots),
        "n_completed_required_per_pair": games_per_pair,
        "total_completed_required": total_completed_required,
        "max_attempt_multiplier": max_attempt_multiplier,
        "max_attempts_per_root_order_block": max_attempts_per_block,
        "maximum_total_attempts": maximum_total_attempts,
        "min_candidate_completion_rate": cfg.head2head.min_candidate_completion_rate,
        "h2h_method_version": H2H_METHOD_VERSION,
        "outcome_schema_version": OUTCOME_SCHEMA_VERSION,
        "rng_scheme_version": RNG_SCHEME_VERSION,
        "planning_state": planning_state.value,
        "total_block_count": total_blocks,
        "worst_scenario_achieved_power": worst_power,
        "previous_equal_block_size_worst_power": previous_power,
        "seat_order_rng_contract": "independent_coordinate_streams",
        "power_validation": power_grid,
    }
    plan["profile"] = resolved_profile_metadata(
        cfg,
        final_candidate_count=len(candidates),
        pair_count=pair_count,
        planned_h2h_games=total_completed_required,
        h2h_games_per_root_order_block=block_games,
    )
    if cfg._game_profile_sha256 is not None:
        plan["game_profile_sha256"] = cfg._game_profile_sha256
    power_path = cfg.h2h_power_plan_path()
    schedule_path = cfg.h2h_block_manifest_path()
    schedule = pd.DataFrame(
        _schedule_rows(
            candidates=candidates,
            family_hash=family_hash,
            schedule_hash=schedule_hash,
            roots=roots,
            block_games=block_games,
            max_attempt_multiplier=max_attempt_multiplier,
            alpha_per_pair=alpha_per_pair,
            target_power=cfg.head2head.target_power,
            worst_power=worst_power,
            game_profile_sha256=cfg._game_profile_sha256,
        )
    )
    for column in ("strategy_a", "strategy_b", "seat1_strategy", "seat2_strategy"):
        schedule[column] = canonical_strategy_ids(
            schedule[column], context=f"H2H schedule {column}"
        )
    family_sources = [
        cfg.strategy_manifest_root_path(),
        cfg.h2h_candidate_family_manifest_path(),
        cfg.h2h_candidate_family_path(),
    ]
    done = stage_done_path(cfg.stage_dir("h2h_power"), "h2h_power")
    expected_outputs = [power_path, schedule_path]
    if not force and stage_is_up_to_date(
        done,
        inputs=family_sources,
        outputs=expected_outputs,
        cfg=cfg,
        stage="h2h_power",
        sidecar_artifacts=expected_outputs,
    ):
        existing_plan = json.loads(power_path.read_text(encoding="utf-8"))
        if existing_plan.get("schedule_hash") != schedule_hash:
            raise RuntimeError("published H2H statistical design differs; use a new output root")
        authorization = _refresh_execution_authorization(cfg, existing_plan, blocked=blocked)
        blocked = authorization["execution_authorization"] != "ready"
        return H2HScheduleArtifacts(
            power_plan=power_path,
            block_manifest=schedule_path,
            planning_state=CompletionState(str(existing_plan["planning_state"])),
            execution_blocked=blocked,
        )

    if power_path.exists() and schedule_path.exists():
        existing_plan = json.loads(power_path.read_text(encoding="utf-8"))
        existing_schedule = pq.read_table(schedule_path).to_pandas()
        if existing_plan != plan or not existing_schedule.equals(schedule):
            raise RuntimeError(
                "published H2H statistical design differs from the requested design; "
                "use a new output root"
            )
        authorization = _refresh_execution_authorization(cfg, existing_plan, blocked=blocked)
        blocked = authorization["execution_authorization"] != "ready"
        write_stage_done(
            done,
            inputs=family_sources,
            outputs=[power_path, schedule_path],
            cfg=cfg,
            stage="h2h_power",
            status="success",
            sidecar_artifacts=[power_path, schedule_path],
        )
        return H2HScheduleArtifacts(
            power_plan=power_path,
            block_manifest=schedule_path,
            planning_state=planning_state,
            execution_blocked=blocked,
        )

    common = _planning_sidecar_common(sources=family_sources, roots=roots)
    power_sidecar = make_artifact_sidecar(
        cfg,
        power_path,
        operation="score_test_power_plan",
        consistency_columns=list(plan),
        grouping_keys=["family_hash"],
        method_contract=h2h_method_contract(
            cfg,
            "score_test_power_plan",
            family_hash=family_hash,
            schedule_hash=schedule_hash,
        ),
        **common,
    )
    write_json_artifact_atomic(plan, power_path, sidecar=power_sidecar)
    schedule_sidecar = make_artifact_sidecar(
        cfg,
        schedule_path,
        operation="construct_pair_root_order_blocks",
        consistency_columns=schedule.columns.tolist(),
        grouping_keys=["pair_id", "root_seed", "order"],
        method_contract=h2h_method_contract(
            cfg,
            "construct_pair_root_order_blocks",
            family_hash=family_hash,
            schedule_hash=schedule_hash,
        ),
        **common,
    )
    write_parquet_artifact_atomic(
        pa.Table.from_pandas(schedule, preserve_index=False),
        schedule_path,
        sidecar=schedule_sidecar,
        codec=cfg.parquet_codec,
    )
    authorization = _refresh_execution_authorization(cfg, plan, blocked=blocked)
    blocked = authorization["execution_authorization"] != "ready"
    write_stage_done(
        done,
        inputs=family_sources,
        outputs=[power_path, schedule_path],
        cfg=cfg,
        stage="h2h_power",
        status="success",
        sidecar_artifacts=[power_path, schedule_path],
    )
    return H2HScheduleArtifacts(
        power_plan=power_path,
        block_manifest=schedule_path,
        planning_state=planning_state,
        execution_blocked=blocked,
    )


def _write_execution_state(
    cfg: AppConfig,
    plan: Mapping[str, Any],
    state: CompletionState,
    *,
    completed_block_count: int,
    block_rows: Sequence[Mapping[str, Any]] | None = None,
    previous: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically publish mutable execution progress outside the power stage."""

    total = int(plan["total_block_count"])
    if not 0 <= completed_block_count <= total:
        raise ValueError("completed H2H block count lies outside the frozen schedule")
    authorization = resolve_cap_authorization(cfg, plan)
    payload = {
        **(previous or {}),
        "family_hash": str(plan["family_hash"]),
        "schedule_hash": str(plan["schedule_hash"]),
        "authorized_total_game_cap": authorization["authorized_total_game_cap"],
        "cap_authorization_sha256": sha256_file(cfg.h2h_cap_authorization_path()),
        "maximum_total_attempts": int(plan["maximum_total_attempts"]),
        "execution_authorization": authorization["execution_authorization"],
        "execution_state": state.value,
        "completed_block_count": completed_block_count,
        "total_block_count": total,
    }
    if plan.get("game_profile_sha256") is not None:
        payload["game_profile_sha256"] = str(plan["game_profile_sha256"])
    if block_rows is not None:
        terminal = [
            row for row in block_rows if str(row["completion_status"]) in _TERMINAL_BLOCK_STATUSES
        ]
        unresolved = [
            row for row in terminal if str(row["completion_status"]) == "unresolved_nonviable"
        ]
        payload.update(
            {
                "terminal_block_count": len(terminal),
                "resolved_block_count": len(terminal) - len(unresolved),
                "unresolved_block_count": len(unresolved),
                "games_attempted": sum(int(row["games_attempted"]) for row in terminal),
                "games_completed": sum(int(row["games_completed"]) for row in terminal),
                "games_safety_limit": sum(int(row["games_safety_limit"]) for row in terminal),
                "replacement_attempt_count": sum(
                    int(row["replacement_attempt_count"]) for row in terminal
                ),
                "substantive_status": (
                    "unresolved_nonviable" if unresolved else "all_pairs_resolved"
                ),
            }
        )
    state_path = cfg.h2h_execution_state_path()
    sources = [
        cfg.h2h_power_plan_path(),
        cfg.h2h_block_manifest_path(),
        cfg.h2h_cap_authorization_path(),
    ]
    sidecar = make_artifact_sidecar(
        cfg,
        state_path,
        producer="h2h_schedule",
        scope=ArtifactScope.H2H_2P,
        source_scope=ArtifactScope.H2H_2P,
        operation="h2h_execution_state",
        baseline="equal_seat_order_rates",
        weighted_quantity="completed_root_order_block_count",
        support_count_role="scheduled_root_order_blocks",
        uncertainty_method=SCORE_TEST_ID,
        replication_unit="independent_h2h_game",
        conditioning=H2H_CONDITIONING,
        consistency_columns=list(payload),
        source_artifacts=sources,
        grouping_keys=["family_hash", "schedule_hash"],
        player_counts=[2],
        required_player_counts=[2],
        missing_cell_policy="fail",
        seed_scope=(
            "both_roots_combined"
            if len(cast(list[int], plan["root_seeds"])) == 2
            else "single_root"
        ),
        method_contract=h2h_method_contract(
            cfg,
            "h2h_execution_state",
            family_hash=str(plan["family_hash"]),
            schedule_hash=str(plan["schedule_hash"]),
        ),
    )
    write_json_artifact_atomic(payload, state_path, sidecar=sidecar)
    return payload


def _refresh_execution_authorization(
    cfg: AppConfig,
    plan: Mapping[str, Any],
    *,
    blocked: bool,
) -> dict[str, Any]:
    """Publish cap authorization without changing immutable statistical design."""

    authorization = resolve_cap_authorization(cfg, plan)
    blocked = authorization["execution_authorization"] != "ready"
    state_path = cfg.h2h_execution_state_path()
    existing: dict[str, Any] = {}
    if state_path.exists():
        try:
            existing = cast(
                dict[str, Any],
                read_json_artifact(
                    state_path,
                    expected_sidecar={
                        "scope": ArtifactScope.H2H_2P.value,
                        "operation": "h2h_execution_state",
                    },
                ),
            )
        except (ArtifactContractError, AuthenticatedContractError):
            # A checkpoint publication may have been interrupted; block files
            # remain the independent authority for exact execution progress.
            existing = {}
        if existing:
            for field in ("family_hash", "schedule_hash", "total_block_count"):
                if existing.get(field) != plan.get(field):
                    raise ValueError(
                        f"H2H execution state conflicts with immutable plan field {field}"
                    )
            if (
                existing.get("execution_authorization") == authorization["execution_authorization"]
                and existing.get("authorized_total_game_cap")
                == authorization["authorized_total_game_cap"]
                and existing.get("cap_authorization_sha256")
                == sha256_file(cfg.h2h_cap_authorization_path())
            ):
                return existing
    state = CompletionState(str(existing.get("execution_state", CompletionState.NOT_STARTED.value)))
    if state in {CompletionState.NOT_STARTED, CompletionState.BLOCKED_BY_CAP}:
        state = CompletionState.BLOCKED_BY_CAP if blocked else CompletionState.NOT_STARTED
    return _write_execution_state(
        cfg,
        plan,
        state,
        completed_block_count=int(existing.get("completed_block_count", 0)),
        previous=existing,
    )


def _winner_seat_counts(frame: pd.DataFrame) -> tuple[int, int, int]:
    if "termination_status" not in frame:
        raise ValueError("H2H simulation rows lack termination_status")
    statuses = frame["termination_status"].astype(str)
    invalid_statuses = sorted(set(statuses).difference({"completed", "safety_limit"}))
    if invalid_statuses:
        raise ValueError(
            f"H2H simulation contains invalid termination statuses: {invalid_statuses}"
        )
    completed = statuses.eq("completed")
    safety_limit = statuses.eq("safety_limit")
    winner_column = next(
        (column for column in ("winner_seat", "winner") if column in frame),
        None,
    )
    if winner_column is None:
        raise ValueError("H2H simulation rows lack winner_seat/winner")
    if frame.loc[safety_limit, winner_column].notna().any():
        raise ValueError("H2H safety-limit attempts cannot identify a winner")
    winners = frame.loc[completed, winner_column].astype(str).str.strip().str.lower()
    seat1 = winners.isin({"1", "p1", "seat1", "seat_1"})
    seat2 = winners.isin({"2", "p2", "seat2", "seat_2"})
    if not (seat1 | seat2).all():
        invalid = sorted(winners.loc[~(seat1 | seat2)].unique().tolist())
        raise ValueError(f"H2H simulation contains invalid winner seats: {invalid}")
    return int(seat1.sum()), int(seat2.sum()), int(safety_limit.sum())


def _attempt_coordinate_range_hash(block: Mapping[str, Any], stop_exclusive: int) -> str:
    """Authenticate one contiguous semantic attempt-coordinate prefix."""

    payload = {
        "rng_scheme_version": int(block["rng_scheme_version"]),
        "purpose": int(block["rng_purpose_namespace"]),
        "root_seed": int(block["root_seed"]),
        "pair_id": int(block["pair_id"]),
        "order": int(block["order"]),
        "attempt_index_start": 0,
        "attempt_index_stop_exclusive": int(stop_exclusive),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _block_progress(
    block: Mapping[str, Any],
    *,
    games_attempted: int,
    games_completed: int,
    games_safety_limit: int,
    wins_seat1: int,
    wins_seat2: int,
) -> dict[str, Any]:
    target = int(block["n_completed_required"])
    max_attempts = int(block["max_attempts"])
    if games_completed >= target:
        completion_status = "complete"
    elif games_attempted >= max_attempts:
        completion_status = "unresolved_nonviable"
    else:
        completion_status = CompletionState.PARTIAL_RESUMABLE.value
    return {
        **{
            key: value
            for key, value in block.items()
            if not str(key).startswith("_")
            and key
            not in {
                "games_attempted",
                "games_completed",
                "games_safety_limit",
                "wins_seat1",
                "wins_seat2",
                "wins_a",
                "wins_b",
                "replacement_attempt_count",
                "completion_status",
                "completion_game_rate",
                "safety_limit_game_rate",
                "authenticated_attempt_index_start",
                "authenticated_attempt_index_stop_exclusive",
                "attempt_coordinate_range_hash",
            }
        },
        # Preserve the established fixed-1,000 terminal schema regardless of
        # whether this result passed through an intermediate checkpoint.
        "wins_a": wins_seat1 if int(block["order"]) == 0 else wins_seat2,
        "wins_b": wins_seat2 if int(block["order"]) == 0 else wins_seat1,
        "games_attempted": games_attempted,
        "games_completed": games_completed,
        "games_safety_limit": games_safety_limit,
        "wins_seat1": wins_seat1,
        "wins_seat2": wins_seat2,
        "replacement_attempt_count": max(0, games_attempted - target),
        "completion_status": completion_status,
        "completion_game_rate": (games_completed / games_attempted if games_attempted else None),
        "safety_limit_game_rate": (
            games_safety_limit / games_attempted if games_attempted else None
        ),
        "authenticated_attempt_index_start": 0,
        "authenticated_attempt_index_stop_exclusive": games_attempted,
        "attempt_coordinate_range_hash": _attempt_coordinate_range_hash(block, games_attempted),
    }


def _simulate_block_from_manifest(
    block: dict[str, Any],
    manifest: pd.DataFrame,
    chunk_games: int,
    oracle_game_profile: GameProfile | None = None,
) -> dict[str, Any]:
    """Advance one root/order block using an already parsed immutable manifest."""

    strategy1 = parse_strategy_identifier(
        block["seat1_strategy"],
        manifest=manifest,
    )
    strategy2 = parse_strategy_identifier(
        block["seat2_strategy"],
        manifest=manifest,
    )
    target = int(block["n_completed_required"])
    max_attempts = int(block["max_attempts"])
    games_attempted = int(block.get("games_attempted", 0))
    games_completed = int(block.get("games_completed", 0))
    games_safety_limit = int(block.get("games_safety_limit", 0))
    wins_seat1 = int(block.get("wins_seat1", 0))
    wins_seat2 = int(block.get("wins_seat2", 0))
    stop = min(max_attempts, games_attempted + chunk_games)
    for attempt_index in range(games_attempted, stop):
        if games_completed >= target:
            break
        game_seed = coordinate_seed(
            RandomPurpose.H2H_GAME,
            root_seed=int(block["root_seed"]),
            k=2,
            pair_id=int(block["pair_id"]),
            order=int(block["order"]),
            attempt_index=attempt_index,
            dtype=np.uint64,
        )
        play_kwargs: dict[str, Any] = {
            "provenance": {
                "root_seed": int(block["root_seed"]),
                "k": 2,
                "shuffle_index": None,
                "game_index": attempt_index,
                "attempt_index": attempt_index,
                "pair_id": int(block["pair_id"]),
                "order": int(block["order"]),
                "deterministic_batch_id": None,
                "game_seed": game_seed,
                "rng_scheme_version": RNG_SCHEME_VERSION,
                "rng_purpose_namespace": int(RandomPurpose.H2H_GAME),
            },
            "player_rng_coordinates": PlayerRngCoordinates(
                purpose=RandomPurpose.H2H_PLAYER,
                root_seed=int(block["root_seed"]),
                k=2,
                pair_id=int(block["pair_id"]),
                order=int(block["order"]),
                attempt_index=attempt_index,
            ),
        }
        if oracle_game_profile is not None:
            limits = oracle_game_profile.h2h_limits(
                root_seed=int(block["root_seed"]),
                pair_id=int(block["pair_id"]),
                order=int(block["order"]),
                attempt_index=attempt_index,
            )
            play_kwargs.update(
                target_score=limits.target_score,
                max_rounds=limits.max_rounds,
            )
        outcome = _play_game(game_seed, [strategy1, strategy2], **play_kwargs)
        games_attempted += 1
        if outcome["termination_status"] == "completed":
            games_completed += 1
            winner = outcome.get("winner_seat")
            if winner == "P1":
                wins_seat1 += 1
            elif winner == "P2":
                wins_seat2 += 1
            else:
                raise ValueError("completed H2H game has no valid winner seat")
        elif outcome["termination_status"] == "safety_limit":
            games_safety_limit += 1
        else:
            raise ValueError(
                f"H2H game has unsupported termination status: {outcome['termination_status']!r}"
            )
    return _block_progress(
        block,
        games_attempted=games_attempted,
        games_completed=games_completed,
        games_safety_limit=games_safety_limit,
        wins_seat1=wins_seat1,
        wins_seat2=wins_seat2,
    )


def _simulate_block(
    block: dict[str, Any],
    strategy_manifest_path: Path,
    chunk_games: int,
    oracle_game_profile: GameProfile | None = None,
) -> dict[str, Any]:
    """Advance one block directly; retained for single-process callers and tests."""

    return _simulate_block_from_manifest(
        block,
        pd.read_parquet(strategy_manifest_path),
        chunk_games,
        oracle_game_profile,
    )


def _initialize_h2h_worker(
    strategy_manifest_path: Path,
    oracle_game_profile: GameProfile | None,
    policy: Any,
    authorized_mapping: list[dict[str, Any]],
    cfg: AppConfig,
    expected_dependencies: str,
) -> None:
    """Load one immutable manifest per worker before processing any blocks."""

    global _H2H_WORKER_INITIALIZATION_SECONDS, _H2H_WORKER_INITIALIZER_REPORT_PENDING
    global _H2H_WORKER_MANIFEST, _H2H_WORKER_MANIFEST_PATH, _H2H_WORKER_PROFILE
    from farkle.utils.scientific_identity import stage_dependency_sha256

    started = time.perf_counter()
    if is_process_pool_worker():
        apply_native_thread_limits(policy)
    if stage_dependency_sha256(cfg, "h2h_execute", observe_worker=True) != expected_dependencies:
        raise ValueError("Worker scientific dependencies differ from the authorized H2H design")
    loaded = False
    candidates = [row["strategy_id"] for row in authorized_mapping]
    if _H2H_WORKER_MANIFEST is None or strategy_manifest_path != _H2H_WORKER_MANIFEST_PATH:
        manifest = pd.read_parquet(
            strategy_manifest_path, filters=[("strategy_id", "in", candidates)]
        )
        if canonical_strategy_mapping(manifest, candidates) != authorized_mapping:
            raise ValueError("Worker strategy mapping differs from authorized H2H design")
        _H2H_WORKER_MANIFEST = manifest
        _H2H_WORKER_MANIFEST_PATH = strategy_manifest_path
        loaded = True
    if canonical_strategy_mapping(_H2H_WORKER_MANIFEST, candidates) != authorized_mapping:
        raise ValueError("Worker strategy mapping differs from authorized H2H design")
    _H2H_WORKER_PROFILE = oracle_game_profile
    if loaded:
        _H2H_WORKER_INITIALIZATION_SECONDS = time.perf_counter() - started
    _H2H_WORKER_INITIALIZER_REPORT_PENDING = _H2H_WORKER_INITIALIZER_REPORT_PENDING or loaded


def _simulate_cached_block(
    task: tuple[dict[str, Any], int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one bounded chunk against worker-initialized immutable state."""

    block, chunk_games = task
    if _H2H_WORKER_MANIFEST is None:
        raise RuntimeError("H2H worker manifest cache was not initialized")
    global _H2H_WORKER_INITIALIZER_REPORT_PENDING
    started = time.perf_counter()
    result = _simulate_block_from_manifest(
        block,
        _H2H_WORKER_MANIFEST,
        chunk_games,
        _H2H_WORKER_PROFILE,
    )
    result["_h2h_simulation_seconds"] = time.perf_counter() - started
    result["_h2h_worker_pid"] = os.getpid()
    result["_h2h_worker_initializer_load"] = int(_H2H_WORKER_INITIALIZER_REPORT_PENDING)
    result["_h2h_worker_initialization_seconds"] = (
        _H2H_WORKER_INITIALIZATION_SECONDS if _H2H_WORKER_INITIALIZER_REPORT_PENDING else 0.0
    )
    _H2H_WORKER_INITIALIZER_REPORT_PENDING = False
    return (
        block,
        result,
    )


def _block_path(cfg: AppConfig, block: Mapping[str, Any]) -> Path:
    return cfg.h2h_block_result_path(
        int(block["pair_id"]),
        int(block["root_seed"]),
        int(block["order"]),
    )


@dataclass(frozen=True)
class _BlockResumeIdentity:
    code: CodeIdentity
    dependencies: str
    schedule_code: CodeIdentity
    schedule: SourceArtifactIdentity


def _read_authenticated_block(
    path: Path,
    block: Mapping[str, Any],
    identity: _BlockResumeIdentity | None = None,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    validate_artifact_sidecar(
        path,
        expected={
            "scope": ArtifactScope.H2H_2P.value,
            "operation": "simulate_root_order_block",
        },
    )
    frame = pq.read_table(path).to_pandas()
    if len(frame) != 1:
        raise ValueError(f"H2H block checkpoint must contain one row: {path}")
    row = cast(dict[str, Any], frame.iloc[0].to_dict())
    immutable_fields: tuple[str, ...] = (
        "block_id",
        "family_hash",
        "schedule_hash",
        "pair_id",
        "root_seed",
        "order",
        "n_completed_required",
        "max_attempts",
        "rng_scheme_version",
        "outcome_schema_version",
        "h2h_method_version",
    )
    if block.get("game_profile_sha256") is not None:
        immutable_fields = (*immutable_fields, "game_profile_sha256")
    mismatched = {
        field: (row.get(field), block.get(field))
        for field in immutable_fields
        if str(row.get(field)) != str(block.get(field))
    }
    if mismatched:
        raise ValueError(
            f"immutable H2H block checkpoint conflicts with schedule: {path}: {mismatched}"
        )
    attempted = int(row["games_attempted"])
    completed = int(row["games_completed"])
    safety_limit = int(row["games_safety_limit"])
    wins_seat1 = int(row["wins_seat1"])
    wins_seat2 = int(row["wins_seat2"])
    target = int(block["n_completed_required"])
    max_attempts = int(block["max_attempts"])
    if not 0 <= completed <= target or not completed <= attempted <= max_attempts:
        raise ValueError(f"H2H block checkpoint has impossible attempt/completion counts: {path}")
    if attempted != completed + safety_limit:
        raise ValueError(f"H2H block checkpoint violates attempt conservation: {path}")
    if wins_seat1 + wins_seat2 != completed:
        raise ValueError(f"H2H block checkpoint wins do not equal completed games: {path}")
    expected_wins_a = wins_seat1 if int(block["order"]) == 0 else wins_seat2
    expected_wins_b = wins_seat2 if int(block["order"]) == 0 else wins_seat1
    if int(row["wins_a"]) != expected_wins_a or int(row["wins_b"]) != expected_wins_b:
        raise ValueError(f"H2H block checkpoint has invalid A/B win orientation: {path}")
    if int(row["replacement_attempt_count"]) != max(0, attempted - target):
        raise ValueError(f"H2H block checkpoint has an invalid replacement count: {path}")
    if (
        int(row["authenticated_attempt_index_start"]) != 0
        or int(row["authenticated_attempt_index_stop_exclusive"]) != attempted
        or str(row["attempt_coordinate_range_hash"])
        != _attempt_coordinate_range_hash(block, attempted)
    ):
        raise ValueError(f"H2H block checkpoint does not authenticate its attempt prefix: {path}")
    expected = _block_progress(
        block,
        games_attempted=attempted,
        games_completed=completed,
        games_safety_limit=safety_limit,
        wins_seat1=wins_seat1,
        wins_seat2=wins_seat2,
    )
    if str(row["completion_status"]) != str(expected["completion_status"]):
        raise ValueError(f"H2H block checkpoint has an invalid completion status: {path}")
    if identity is not None:
        from farkle.utils.scientific_reuse import compatible_producer

        metadata = load_authenticated_sidecar(path)
        if (
            metadata.source_artifacts != (identity.schedule,)
            or metadata.stage_identity.immutable_design_identities.get("stage_dependencies_v1")
            != identity.dependencies
            or not compatible_producer(metadata.stage_identity, identity.code)
        ):
            raise AuthenticatedContractError(
                f"H2H block producer or frozen schedule differs at {path}"
            )
        if row[
            "completion_status"
        ] not in _TERMINAL_BLOCK_STATUSES and metadata.stage_identity.code not in (
            identity.code,
            identity.schedule_code,
        ):
            raise AuthenticatedContractError(
                f"Advancing the partial H2H block at {path} would discard its producer provenance; "
                "resume this prefix with its producer revision or use a new output root"
            )
    return row


def _read_existing_block(
    path: Path,
    block: Mapping[str, Any],
    identity: _BlockResumeIdentity | None = None,
) -> dict[str, Any] | None:
    """Return one valid checkpoint or classify only its coordinate as pending."""

    try:
        return _read_authenticated_block(path, block, identity)
    except (
        ArtifactContractError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        pa.ArrowInvalid,
    ):
        # Data without its matching sidecar is never trusted or re-sidecarred.
        # The immutable schedule coordinate is replayed and atomically replaces
        # the unauthenticated pair.
        return None


def _valid_existing_block(path: Path, block: Mapping[str, Any]) -> bool:
    row = _read_existing_block(path, block)
    return row is not None and str(row["completion_status"]) in _TERMINAL_BLOCK_STATUSES


def _normalize_runner_result(
    block: Mapping[str, Any],
    result: Mapping[str, Any],
) -> dict[str, Any]:
    """Canonicalize a runner result and reject non-advancing partial work."""

    for field in ("block_id", "family_hash", "schedule_hash"):
        if str(result.get(field)) != str(block[field]):
            raise ValueError(f"H2H block runner changed immutable field {field}")
    completed = int(result.get("games_completed", block.get("games_completed", 0)))
    wins_seat1 = int(result.get("wins_seat1", block.get("wins_seat1", 0)))
    wins_seat2 = int(result.get("wins_seat2", block.get("wins_seat2", 0)))
    safety_limit = int(result.get("games_safety_limit", block.get("games_safety_limit", 0)))
    if "games_attempted" in result:
        attempted = int(result["games_attempted"])
    elif "games_safety_limit" in result:
        attempted = completed + safety_limit
    else:
        # Test/custom runners that return a fully completed Bernoulli block
        # remain valid, but production runners must report attempts explicitly.
        attempted = completed
    target = int(block["n_completed_required"])
    max_attempts = int(block["max_attempts"])
    if not 0 <= completed <= target or not completed <= attempted <= max_attempts:
        raise ValueError("H2H block runner returned impossible attempt/completion counts")
    if attempted != completed + safety_limit:
        raise ValueError("H2H block runner violated attempt conservation")
    if wins_seat1 + wins_seat2 != completed:
        raise ValueError("H2H block runner wins do not equal completed games")
    normalized = _block_progress(
        block,
        games_attempted=attempted,
        games_completed=completed,
        games_safety_limit=safety_limit,
        wins_seat1=wins_seat1,
        wins_seat2=wins_seat2,
    )
    supplied_status = result.get("completion_status")
    if supplied_status is not None and str(supplied_status) != str(normalized["completion_status"]):
        raise ValueError("H2H block runner returned an inconsistent completion status")
    previous_attempted = int(block.get("games_attempted", 0))
    if (
        str(normalized["completion_status"]) not in _TERMINAL_BLOCK_STATUSES
        and attempted <= previous_attempted
    ):
        raise RuntimeError("H2H block runner made no durable attempt progress")
    return normalized


def _write_block(
    cfg: AppConfig,
    result: dict[str, Any],
    *,
    schedule_path: Path,
    roots: tuple[int, ...],
) -> Path:
    path = _block_path(cfg, result)
    frame = pd.DataFrame([result])
    for column in ("strategy_a", "strategy_b", "seat1_strategy", "seat2_strategy"):
        frame[column] = canonical_strategy_ids(
            frame[column],
            context=f"H2H block {column}",
        )
    sidecar = make_artifact_sidecar(
        cfg,
        path,
        producer="h2h_schedule",
        scope=ArtifactScope.H2H_2P,
        source_scope=ArtifactScope.H2H_2P,
        operation="simulate_root_order_block",
        baseline="equal_seat_order_rates",
        weighted_quantity="seat1_win_count",
        support_count_role="attempted_and_completed_games_per_root_order_block",
        uncertainty_method=SCORE_TEST_ID,
        replication_unit="independent_h2h_game",
        conditioning=H2H_CONDITIONING,
        consistency_columns=frame.columns.tolist(),
        source_artifacts=[schedule_path],
        grouping_keys=["pair_id", "root_seed", "order"],
        player_counts=[2],
        required_player_counts=[2],
        missing_cell_policy="fail",
        seed_scope="both_roots_combined" if len(roots) == 2 else "single_root",
        method_contract=h2h_method_contract(
            cfg,
            "simulate_root_order_block",
            family_hash=str(result["family_hash"]),
            schedule_hash=str(result["schedule_hash"]),
        ),
    )
    write_parquet_artifact_atomic(
        pa.Table.from_pandas(frame, preserve_index=False),
        path,
        sidecar=sidecar,
        codec=cfg.parquet_codec,
    )
    return path


BlockRunner = Callable[[dict[str, Any], Path, int], dict[str, Any]]


def _completed_execution_is_recoverable(
    plan: Mapping[str, Any],
    *,
    state_path: Path,
    output: Path,
    block_paths: tuple[Path, ...],
) -> bool:
    """Validate completed immutable work after a missing final stage stamp."""

    if not state_path.exists() or not output.exists():
        return False
    try:
        execution = cast(
            dict[str, Any],
            read_json_artifact(
                state_path,
                expected_sidecar={
                    "scope": ArtifactScope.H2H_2P.value,
                    "operation": "h2h_execution_state",
                },
            ),
        )
        output_sidecar = validate_artifact_sidecar(
            output,
            expected={
                "scope": ArtifactScope.H2H_2P.value,
                "operation": "concatenate_root_order_blocks",
            },
        )
    except ArtifactContractError:
        return False
    if execution.get("execution_state") != CompletionState.COMPLETE_VALID.value:
        return False
    expected_identity = {
        "family_hash": str(plan["family_hash"]),
        "schedule_hash": str(plan["schedule_hash"]),
        "completed_block_count": len(block_paths),
        "total_block_count": len(block_paths),
    }
    mismatched = {
        key: (execution.get(key), value)
        for key, value in expected_identity.items()
        if execution.get(key) != value
    }
    if mismatched:
        raise ValueError(
            f"completed H2H execution state conflicts with the power plan: {mismatched}"
        )
    expected_sources = [str(path) for path in block_paths]
    if output_sidecar.artifact_contract_version == 3:
        authenticated_output = load_authenticated_sidecar(output)
        recorded_hashes = sorted(
            source.artifact.content_sha256 for source in authenticated_output.source_artifacts
        )
        current_hashes = sorted(sha256_file(path) for path in block_paths)
        if recorded_hashes != current_hashes:
            raise ValueError("completed H2H aggregate does not reference the frozen block set")
    elif output_sidecar.source_artifacts != expected_sources:
        raise ValueError("completed H2H aggregate does not reference the frozen block set")
    try:
        for path in block_paths:
            validate_artifact_sidecar(
                path,
                expected={
                    "scope": ArtifactScope.H2H_2P.value,
                    "operation": "simulate_root_order_block",
                },
            )
    except ArtifactContractError:
        return False
    return True


def execute_h2h_schedule(
    cfg: AppConfig,
    *,
    n_jobs: int | None = None,
    chunk_games: int = DEFAULT_H2H_CHECKPOINT_ATTEMPT_LIMIT,
    oracle_game_profile: GameProfile | None = None,
) -> H2HExecutionArtifacts:
    """Execute a scientific plan with its authorized built-in implementation."""
    return _execute_h2h_schedule(
        cfg,
        n_jobs=n_jobs,
        chunk_games=chunk_games,
        oracle_game_profile=oracle_game_profile,
    )


@stage_action("h2h_execute", also=("h2h_power",))
def _execute_h2h_schedule(
    cfg: AppConfig,
    *,
    n_jobs: int | None = None,
    chunk_games: int = DEFAULT_H2H_CHECKPOINT_ATTEMPT_LIMIT,
    synthetic_runner: BlockRunner | None = None,
    oracle_game_profile: GameProfile | None = None,
) -> H2HExecutionArtifacts:
    threads = (
        cfg.resources.native_threads_per_worker
        if cfg.resource_limiter_mode.value == "enabled"
        else None
    )
    with threadpool_limits(limits=threads):
        return _execute_blocks(
            cfg,
            n_jobs=n_jobs,
            chunk_games=chunk_games,
            synthetic_runner=synthetic_runner,
            oracle_game_profile=oracle_game_profile,
        )


def _execute_blocks(
    cfg: AppConfig,
    *,
    n_jobs: int | None,
    chunk_games: int,
    synthetic_runner: BlockRunner | None,
    oracle_game_profile: GameProfile | None,
) -> H2HExecutionArtifacts:
    """Execute missing immutable blocks and publish their row-preserving union.

    ``chunk_games`` is the execution-only maximum number of attempt
    coordinates between durable block states.  Valid authenticated prefixes
    remain resumable when that operational bound changes.
    """

    recorder = current_supervisor_recorder()
    scope = current_supervisor_scope()
    source_auth_started = time.perf_counter()
    operator_wait_seconds = 0.0

    def record_wait(seconds: float) -> None:
        nonlocal operator_wait_seconds
        operator_wait_seconds = seconds

    def startup_timings() -> dict[str, float]:
        return {
            "operator_wait_seconds": operator_wait_seconds,
            "source_authentication_seconds": max(
                0.0, time.perf_counter() - source_auth_started - operator_wait_seconds
            ),
        }

    if scope is not None:
        scope.update(phase="h2h_source_authentication", state="authenticating")
    if chunk_games < 1:
        raise ValueError("chunk_games must be positive")
    profile_sha256 = oracle_game_profile.sha256 if oracle_game_profile is not None else None
    if profile_sha256 != cfg._game_profile_sha256:
        raise ValueError("H2H game profile does not match the authenticated run context")
    plan_path = cfg.h2h_power_plan_path()
    schedule_path = cfg.h2h_block_manifest_path()
    state_path = cfg.h2h_execution_state_path()
    output = cfg.h2h_order_counts_path()
    done = stage_done_path(cfg.stage_dir("h2h_execute"), "h2h_execute")
    validate_artifact_sidecar(
        plan_path,
        expected={"scope": ArtifactScope.H2H_2P.value, "operation": "score_test_power_plan"},
    )
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("planning_state") != CompletionState.COMPLETE_VALID.value:
        raise RuntimeError("H2H execution requires a complete valid power plan")
    design = plan.get("frozen_design")
    if not isinstance(design, dict) or design.get("engine") != (
        BUILTIN_ENGINE if synthetic_runner is None else SYNTHETIC_ENGINE
    ):
        raise AuthenticatedContractError(
            "H2H execution engine does not match the frozen authorization; "
            "preserve the existing plan and use an appropriately issued plan"
        )
    _refresh_execution_authorization(cfg, plan, blocked=False)
    try:
        resolve_cap_authorization(cfg, plan, request=True, record_wait=record_wait)
    except H2HAuthorizationRequired:
        if recorder is not None and scope is not None:
            recorder.record_completion_summary(
                f"{scope.scope}:h2h_execute",
                stage="h2h_execute",
                summary={
                    **startup_timings(),
                    "h2h_execution_seconds": 0.0,
                    "completion_status": "blocked_by_cap",
                },
            )
        raise
    _refresh_execution_authorization(cfg, plan, blocked=False)
    validate_artifact_sidecar(
        schedule_path,
        expected={
            "scope": ArtifactScope.H2H_2P.value,
            "operation": "construct_pair_root_order_blocks",
        },
    )
    schedule = (
        pq.read_table(schedule_path)
        .to_pandas()
        .sort_values(["pair_id", "root_index", "order"], kind="mergesort")
    )
    schedule_hashes = set(schedule["schedule_hash"].astype(str))
    if schedule_hashes != {str(plan.get("schedule_hash"))}:
        raise ValueError("H2H block manifest does not match the power-plan schedule hash")
    roots = tuple(int(value) for value in plan["root_seeds"])
    records = cast(list[dict[str, Any]], schedule.to_dict(orient="records"))
    total_blocks = len(records)
    total_pairs = int(schedule["pair_id"].nunique())
    total_planned_games = int(schedule["n_completed_required"].sum())
    block_paths = tuple(_block_path(cfg, record) for record in records)
    stage_outputs = [cfg.h2h_cap_authorization_path(), state_path, output, *block_paths]
    if stage_is_up_to_date(
        done,
        inputs=[plan_path, schedule_path],
        outputs=stage_outputs,
        cfg=cfg,
        stage="h2h_execute",
        sidecar_artifacts=stage_outputs,
    ):
        artifacts = H2HExecutionArtifacts(
            execution_state=state_path,
            order_counts=output,
            block_paths=block_paths,
        )
        if recorder is not None and scope is not None:
            recorder.record_completion_summary(
                f"{scope.scope}:h2h_execute",
                stage="h2h_execute",
                summary={
                    **startup_timings(),
                    "h2h_execution_seconds": 0.0,
                    "candidate_pairs": total_pairs,
                    "total_blocks": total_blocks,
                    "completed_blocks": total_blocks,
                    "planned_games": total_planned_games,
                    "completion_status": "reused",
                    "reconciled_from": "authenticated_stage_completion",
                },
            )
        return artifacts
    if _completed_execution_is_recoverable(
        plan,
        state_path=state_path,
        output=output,
        block_paths=block_paths,
    ):
        timings = startup_timings()
        write_stage_done(
            done,
            inputs=[plan_path, schedule_path],
            outputs=stage_outputs,
            cfg=cfg,
            stage="h2h_execute",
            sidecar_artifacts=[cfg.h2h_cap_authorization_path(), state_path, output],
        )
        artifacts = H2HExecutionArtifacts(
            execution_state=state_path,
            order_counts=output,
            block_paths=block_paths,
        )
        if recorder is not None and scope is not None:
            recorder.record_completion_summary(
                f"{scope.scope}:h2h_execute",
                stage="h2h_execute",
                summary={
                    **timings,
                    "h2h_execution_seconds": 0.0,
                    "candidate_pairs": total_pairs,
                    "completed_pairs": total_pairs,
                    "total_blocks": total_blocks,
                    "completed_blocks": total_blocks,
                    "planned_games": total_planned_games,
                    "completion_status": "completion_stamp_recovered",
                    "reconciled_from": "authenticated_h2h_block_checkpoints",
                },
            )
        return artifacts
    pending: list[dict[str, Any]] = []
    completed_games = 0
    attempted_games = 0
    safety_limit_games = 0
    replacement_attempts = 0
    blocks_per_pair = {
        int(cast(Any, pair_id)): int(count)
        for pair_id, count in schedule.groupby("pair_id", sort=True).size().items()
    }
    from farkle.utils.authenticated_contract import capture_source_artifact_unbound
    from farkle.utils.release_identity import _source_role

    schedule_owner = load_authenticated_sidecar(schedule_path)
    resume_identity = _BlockResumeIdentity(
        producer_code_identity(cfg),
        cfg.stage_config_sha("h2h_execute"),
        schedule_owner.stage_identity.code,
        capture_source_artifact_unbound(schedule_path, logical_role=_source_role(schedule_owner)),
    )
    pair_progress = _CompletedPairProgress(blocks_per_pair)
    for record, path in zip(records, block_paths, strict=True):
        checkpoint = _read_existing_block(path, record, resume_identity)
        if checkpoint is None:
            pending.append(record)
        else:
            completed_games += int(checkpoint["games_completed"])
            attempted_games += int(checkpoint["games_attempted"])
            safety_limit_games += int(checkpoint["games_safety_limit"])
            replacement_attempts += int(checkpoint["replacement_attempt_count"])
            if str(checkpoint["completion_status"]) not in _TERMINAL_BLOCK_STATUSES:
                pending.append(checkpoint)
            else:
                pair_progress.record_terminal(checkpoint)
    completed_games_at_start = completed_games
    completed_block_count = len(records) - len(pending)
    checkpoint_interval = min(
        _EXECUTION_STATE_CHECKPOINT_BLOCKS,
        max(1, len(records) // 10),
    )
    last_checkpoint_count = completed_block_count
    completed_chunks = 0
    checkpoint_writes = 0
    checkpoint_bytes = 0
    execution_state_writes = 0
    executor_generation = 0
    scheduled_chunks = 0
    maximum_scheduled_attempts_per_chunk = 0
    worker_initializer_loads = 0
    worker_initialization_seconds = 0.0
    simulation_worker_seconds = 0.0
    executor_generation_wall_seconds = 0.0
    executor_construction_seconds = 0.0
    executor_shutdown_seconds = 0.0
    block_checkpoint_seconds = 0.0
    execution_state_seconds = 0.0
    final_block_authentication_seconds = 0.0
    aggregate_publication_seconds = 0.0
    completion_publication_seconds = 0.0
    sidecar_publications = 0
    sidecar_bytes = 0
    worker_attempts: dict[int, int] = {}
    worker_simulation_seconds: dict[int, float] = {}
    scheduler_state: dict[str, object] = {}
    timings = startup_timings()
    execution_started = time.perf_counter()

    def progress_payload(**scheduler: object) -> dict[str, object]:
        elapsed = max(0.0, time.perf_counter() - execution_started)
        completed_this_run = max(0, completed_games - completed_games_at_start)
        rate = completed_this_run / elapsed if elapsed > 0 else 0.0
        remaining = max(0, total_planned_games - completed_games)
        return {
            "candidate_pairs": total_pairs,
            "completed_pairs": pair_progress.completed_pairs,
            "total_blocks": total_blocks,
            "completed_blocks": completed_block_count,
            "pending_blocks": max(0, total_blocks - completed_block_count),
            "planned_games": total_planned_games,
            "completed_games": completed_games,
            "completed_games_this_run": completed_this_run,
            "attempted_games": attempted_games,
            "safety_limit_games": safety_limit_games,
            "replacement_attempts": replacement_attempts,
            "completed_game_coordinates": completed_games,
            "attempt_coordinates_covered": attempted_games,
            "completed_chunks": completed_chunks,
            "scheduled_chunks": scheduled_chunks,
            "checkpoint_writes": checkpoint_writes,
            "checkpoint_bytes": checkpoint_bytes,
            "sidecar_publications": sidecar_publications,
            "sidecar_bytes": sidecar_bytes,
            "execution_state_writes": execution_state_writes,
            "executor_generation": executor_generation,
            "worker_initializer_loads": worker_initializer_loads,
            "maximum_scheduled_attempts_per_chunk": maximum_scheduled_attempts_per_chunk,
            "games_per_second": rate,
            "eta_seconds": remaining / rate if rate > 0 else None,
            **scheduler_state,
            **scheduler,
        }

    def update_progress(*, state: str = "working", **scheduler: object) -> None:
        if scope is not None:
            scope.update(
                phase="h2h_execution",
                state=state,
                progress=progress_payload(**scheduler),
            )

    if pending:
        execution_state_started = time.perf_counter()
        _write_execution_state(
            cfg,
            plan,
            CompletionState.PARTIAL_RESUMABLE,
            completed_block_count=completed_block_count,
        )
        execution_state_seconds += time.perf_counter() - execution_state_started
        execution_state_writes += 1
        sidecar_publications += 1
        with contextlib.suppress(OSError):
            sidecar_bytes += sidecar_path(state_path).stat().st_size
    update_progress(state="resuming" if completed_block_count else "working")

    def checkpoint_execution_state() -> None:
        nonlocal execution_state_seconds, execution_state_writes, last_checkpoint_count
        nonlocal sidecar_bytes, sidecar_publications
        if completed_block_count - last_checkpoint_count < checkpoint_interval:
            return
        execution_state_started = time.perf_counter()
        _write_execution_state(
            cfg,
            plan,
            CompletionState.PARTIAL_RESUMABLE,
            completed_block_count=completed_block_count,
        )
        execution_state_seconds += time.perf_counter() - execution_state_started
        execution_state_writes += 1
        sidecar_publications += 1
        with contextlib.suppress(OSError):
            sidecar_bytes += sidecar_path(state_path).stat().st_size
        last_checkpoint_count = completed_block_count

    manifest_path = cfg.strategy_manifest_root_path()
    if pending and not manifest_path.exists():
        raise FileNotFoundError(f"strategy manifest is required for H2H execution: {manifest_path}")

    configured_jobs = cfg.head2head.n_jobs if n_jobs is None else n_jobs
    policy = resolve_stage_parallel_policy(
        "head2head",
        cfg.head2head,
        n_jobs_override=configured_jobs,
        resources=cfg.resources,
    )
    worker_count = policy.process_workers
    scheduler_state.update(
        requested_workers=configured_jobs,
        resolved_workers=worker_count,
        effective_workers=worker_count,
        created_workers=0,
        live_workers=0,
        peak_live_workers=0,
        pending_work_units=0,
        in_flight_work_units=0,
        executor_mode=(
            "no_pending_work"
            if not pending
            else "process_pool" if worker_count > 1 else "intentional_serial"
        ),
    )
    update_progress()
    memory_guard = make_process_tree_memory_guard(cfg.resources)
    memory_guard.check_before_schedule(force=True)
    if synthetic_runner is not None and worker_count != 1:
        raise ValueError("custom H2H block runners require n_jobs=1")
    scheduler_active_count = 0
    scheduler_generation = 0

    def scheduler_progress(event: Mapping[str, object]) -> None:
        nonlocal executor_construction_seconds, executor_shutdown_seconds
        event_name = str(event.get("event", "working"))
        if event_name == "executor_start":
            # Replacement generations own new process pools; retain their measured topology.
            scheduler_state.update(
                created_workers=0,
                live_workers=0,
                peak_live_workers=0,
                cleanly_terminated_workers=0,
            )
        # Keep the configured request (including 0=auto), while forwarding the
        # actual admitted process pool size and process observations from process_map.
        for field in (
            "resolved_workers",
            "effective_workers",
            "created_workers",
            "live_workers",
            "peak_live_workers",
            "cleanly_terminated_workers",
            "executor_mode",
            "nested_process_pool_suppressed",
        ):
            if field in event:
                scheduler_state[field] = event[field]
        if "worker_count" in event:
            scheduler_state["effective_workers"] = event["worker_count"]
        if event_name == "executor_constructed":
            construction = event.get("executor_construction_seconds", 0.0)
            if isinstance(construction, (int, float)):
                executor_construction_seconds += float(construction)
        elif event_name == "executor_complete":
            shutdown = event.get("executor_shutdown_seconds", 0.0)
            if isinstance(shutdown, (int, float)):
                executor_shutdown_seconds += float(shutdown)
        pending_value = event.get("pending", 0)
        pending_futures = pending_value if isinstance(pending_value, int) else 0
        scheduler_state["pending_work_units"] = pending_futures
        scheduler_state["in_flight_work_units"] = pending_futures
        resolved = scheduler_state["resolved_workers"]
        current_workers = resolved if isinstance(resolved, int) else worker_count
        state = {
            "schedule_check": "waiting_for_memory",
            "waiting_on_futures": "waiting_on_futures",
            "cancelling": "cancelling",
        }.get(event_name, "working")
        update_progress(
            state=state,
            scheduler_event=event_name,
            submitted_chunks=event.get("submitted"),
            completed_futures=event.get("completed"),
            pending_futures=pending_futures,
            active_workers=min(current_workers, pending_futures),
            queued_chunks=max(0, pending_futures - current_workers),
            long_tail=(scheduler_active_count <= worker_count or scheduler_generation > 1),
        )

    if synthetic_runner is None and pending:
        # ``process_map`` is the shared bounded-submission policy.  Process
        # workers receive the inherited Step 5.5 Job/cgroup boundary before
        # this initializer loads the manifest or allocates model state.
        active_chunks = pending
        while active_chunks:
            executor_generation += 1
            scheduler_active_count = len(active_chunks)
            scheduler_generation = executor_generation
            next_chunks: list[dict[str, Any]] = []
            chunk_plans = [
                plan_h2h_chunk(block, max_attempts_per_checkpoint=chunk_games)
                for block in active_chunks
            ]
            if any(plan.attempt_count <= 0 for plan in chunk_plans):
                raise RuntimeError("H2H scheduler produced a non-advancing chunk plan")
            scheduled_chunks += len(chunk_plans)
            maximum_scheduled_attempts_per_chunk = max(
                maximum_scheduled_attempts_per_chunk,
                *(plan.attempt_count for plan in chunk_plans),
            )
            tasks = (
                (block, plan.attempt_count)
                for block, plan in zip(active_chunks, chunk_plans, strict=True)
            )
            executor_started = time.perf_counter()
            active_workers = min(worker_count, len(active_chunks))

            try:
                for previous, raw_result in process_map(
                    _simulate_cached_block,
                    tasks,
                    n_jobs=active_workers,
                    initializer=_initialize_h2h_worker,
                    initargs=(
                        manifest_path,
                        oracle_game_profile,
                        policy,
                        plan["frozen_design"]["strategy_mapping"],
                        cfg,
                        plan["frozen_design"]["execution_dependencies_sha256"],
                    ),
                    window=active_workers * cfg.resources.max_in_flight_per_worker,
                    mp_context=resolve_mp_context(cfg.analysis.mp_start_method),
                    memory_guard=memory_guard,
                    progress_callback=scheduler_progress,
                ):
                    simulation_seconds = float(raw_result.get("_h2h_simulation_seconds", 0.0))
                    initialization_seconds = float(
                        raw_result.get("_h2h_worker_initialization_seconds", 0.0)
                    )
                    initializer_load = int(raw_result.get("_h2h_worker_initializer_load", 0))
                    worker_pid = int(raw_result.get("_h2h_worker_pid", 0))
                    worker_initializer_loads += initializer_load
                    worker_initialization_seconds += initialization_seconds
                    simulation_worker_seconds += simulation_seconds
                    result = _normalize_runner_result(previous, raw_result)
                    attempted_delta = int(result["games_attempted"]) - int(
                        previous.get("games_attempted", 0)
                    )
                    completed_delta = int(result["games_completed"]) - int(
                        previous.get("games_completed", 0)
                    )
                    safety_delta = int(result["games_safety_limit"]) - int(
                        previous.get("games_safety_limit", 0)
                    )
                    replacement_delta = int(result["replacement_attempt_count"]) - int(
                        previous.get("replacement_attempt_count", 0)
                    )
                    if worker_pid:
                        worker_attempts[worker_pid] = worker_attempts.get(worker_pid, 0) + (
                            attempted_delta
                        )
                        worker_simulation_seconds[worker_pid] = (
                            worker_simulation_seconds.get(worker_pid, 0.0) + simulation_seconds
                        )
                    checkpoint_started = time.perf_counter()
                    _write_block(
                        cfg,
                        result,
                        schedule_path=schedule_path,
                        roots=roots,
                    )
                    block_checkpoint_seconds += time.perf_counter() - checkpoint_started
                    completed_chunks += 1
                    completed_games += completed_delta
                    attempted_games += attempted_delta
                    safety_limit_games += safety_delta
                    replacement_attempts += replacement_delta
                    checkpoint_writes += 1
                    sidecar_publications += 1
                    with contextlib.suppress(OSError):
                        checkpoint_bytes += _block_path(cfg, result).stat().st_size
                        sidecar_bytes += sidecar_path(_block_path(cfg, result)).stat().st_size
                    if str(result["completion_status"]) in _TERMINAL_BLOCK_STATUSES:
                        completed_block_count += 1
                        pair_progress.record_terminal(result)
                        checkpoint_execution_state()
                    else:
                        next_chunks.append(result)
                    update_progress(
                        active_blocks=len(active_chunks),
                        next_generation_blocks=len(next_chunks),
                        long_tail=(len(active_chunks) <= worker_count or executor_generation > 1),
                    )
            finally:
                executor_generation_wall_seconds += time.perf_counter() - executor_started
            # Canonical submission order is independent of the order in which
            # worker futures completed.
            active_chunks = sorted(
                next_chunks,
                key=lambda item: (
                    int(item["pair_id"]),
                    int(item["root_index"]),
                    int(item["order"]),
                ),
            )
    elif pending and synthetic_runner is not None:
        # Custom runners are intentionally serial test/instrumentation hooks.
        for block in pending:
            current = block
            while True:
                memory_guard.check_before_schedule()
                chunk_plan = plan_h2h_chunk(
                    current,
                    max_attempts_per_checkpoint=chunk_games,
                )
                if chunk_plan.attempt_count <= 0:
                    raise RuntimeError("H2H scheduler produced a non-advancing chunk plan")
                scheduled_chunks += 1
                maximum_scheduled_attempts_per_chunk = max(
                    maximum_scheduled_attempts_per_chunk,
                    chunk_plan.attempt_count,
                )
                simulation_started = time.perf_counter()
                result = _normalize_runner_result(
                    current,
                    synthetic_runner(current, manifest_path, chunk_plan.attempt_count),
                )
                simulation_worker_seconds += time.perf_counter() - simulation_started
                checkpoint_started = time.perf_counter()
                _write_block(cfg, result, schedule_path=schedule_path, roots=roots)
                block_checkpoint_seconds += time.perf_counter() - checkpoint_started
                completed_chunks += 1
                completed_delta = int(result["games_completed"]) - int(
                    current.get("games_completed", 0)
                )
                attempted_delta = int(result["games_attempted"]) - int(
                    current.get("games_attempted", 0)
                )
                completed_games += completed_delta
                attempted_games += attempted_delta
                safety_limit_games += int(result["games_safety_limit"]) - int(
                    current.get("games_safety_limit", 0)
                )
                replacement_attempts += int(result["replacement_attempt_count"]) - int(
                    current.get("replacement_attempt_count", 0)
                )
                checkpoint_writes += 1
                sidecar_publications += 1
                with contextlib.suppress(OSError):
                    checkpoint_bytes += _block_path(cfg, result).stat().st_size
                    sidecar_bytes += sidecar_path(_block_path(cfg, result)).stat().st_size
                terminal = str(result["completion_status"]) in _TERMINAL_BLOCK_STATUSES
                if terminal:
                    completed_block_count += 1
                    pair_progress.record_terminal(result)
                    checkpoint_execution_state()
                update_progress(effective_workers=1, active_blocks=1)
                if terminal:
                    break
                current = result

    completed_records: list[dict[str, Any]] = []
    final_authentication_started = time.perf_counter()
    h2h_execution_seconds = final_authentication_started - execution_started
    if scope is not None:
        scope.update(phase="h2h_final_validation", state="authenticating")
    for record, path in zip(records, block_paths, strict=True):
        block_row = _read_existing_block(path, record, resume_identity)
        if block_row is None or str(block_row["completion_status"]) not in (
            _TERMINAL_BLOCK_STATUSES
        ):
            raise RuntimeError(f"scheduled H2H block did not complete: {path}")
        completed_records.append(block_row)
    final_block_authentication_seconds += time.perf_counter() - final_authentication_started
    memory_guard.check_before_schedule(force=True)
    combined = pd.DataFrame(completed_records).sort_values(
        ["pair_id", "root_index", "order"], kind="mergesort"
    )
    for column in ("strategy_a", "strategy_b", "seat1_strategy", "seat2_strategy"):
        combined[column] = canonical_strategy_ids(
            combined[column],
            context=f"H2H aggregate {column}",
        )
    aggregate_publication_started = time.perf_counter()
    sidecar = make_artifact_sidecar(
        cfg,
        output,
        producer="h2h_schedule",
        scope=ArtifactScope.H2H_2P,
        source_scope=ArtifactScope.H2H_2P,
        operation="concatenate_root_order_blocks",
        baseline="equal_seat_order_rates",
        weighted_quantity="seat1_win_count",
        support_count_role="attempted_and_completed_games_per_root_order_block",
        uncertainty_method=SCORE_TEST_ID,
        replication_unit="independent_h2h_game",
        conditioning=H2H_CONDITIONING,
        consistency_columns=combined.columns.tolist(),
        source_artifacts=list(block_paths),
        grouping_keys=["pair_id", "root_seed", "order"],
        player_counts=[2],
        required_player_counts=[2],
        missing_cell_policy="fail",
        seed_scope="both_roots_combined" if len(roots) == 2 else "single_root",
        method_contract=h2h_method_contract(
            cfg,
            "concatenate_root_order_blocks",
            family_hash=str(plan["family_hash"]),
            schedule_hash=str(plan["schedule_hash"]),
        ),
    )
    write_parquet_artifact_atomic(
        pa.Table.from_pandas(combined, preserve_index=False),
        output,
        sidecar=sidecar,
        codec=cfg.parquet_codec,
    )
    aggregate_publication_seconds += time.perf_counter() - aggregate_publication_started
    sidecar_publications += 1
    with contextlib.suppress(OSError):
        sidecar_bytes += sidecar_path(output).stat().st_size
    execution_state_started = time.perf_counter()
    _write_execution_state(
        cfg,
        plan,
        CompletionState.COMPLETE_VALID,
        completed_block_count=len(records),
        block_rows=completed_records,
    )
    execution_state_seconds += time.perf_counter() - execution_state_started
    execution_state_writes += 1
    sidecar_publications += 1
    with contextlib.suppress(OSError):
        sidecar_bytes += sidecar_path(state_path).stat().st_size
    completion_started = time.perf_counter()
    write_stage_done(
        done,
        inputs=[plan_path, schedule_path],
        outputs=stage_outputs,
        cfg=cfg,
        stage="h2h_execute",
        sidecar_artifacts=[cfg.h2h_cap_authorization_path(), state_path, output],
    )
    completion_publication_seconds += time.perf_counter() - completion_started
    if recorder is not None and scope is not None:
        final_completed_games = sum(int(row["games_completed"]) for row in completed_records)
        final_attempted_games = sum(int(row["games_attempted"]) for row in completed_records)
        per_worker_attempt_rates = sorted(
            worker_attempts[pid] / worker_simulation_seconds[pid]
            for pid in worker_attempts
            if worker_simulation_seconds.get(pid, 0.0) > 0.0
        )
        critical_worker_simulation_seconds = max(
            worker_simulation_seconds.values(),
            default=0.0,
        )
        recorder.record_completion_summary(
            f"{scope.scope}:h2h_execute",
            stage="h2h_execute",
            summary={
                "candidate_pairs": total_pairs,
                "completed_pairs": total_pairs,
                "total_blocks": total_blocks,
                "completed_blocks": len(completed_records),
                "planned_games": total_planned_games,
                "completed_games": final_completed_games,
                "attempted_games": final_attempted_games,
                "safety_limit_games": sum(
                    int(row["games_safety_limit"]) for row in completed_records
                ),
                "replacement_attempts": sum(
                    int(row["replacement_attempt_count"]) for row in completed_records
                ),
                "scheduled_chunks": scheduled_chunks,
                "completed_chunks": completed_chunks,
                "checkpoint_writes": checkpoint_writes,
                "checkpoint_bytes": checkpoint_bytes,
                "sidecar_publications": sidecar_publications,
                "sidecar_bytes": sidecar_bytes,
                "execution_state_writes": execution_state_writes,
                "executor_generations": executor_generation,
                "worker_initializer_loads": worker_initializer_loads,
                "worker_initialization_seconds": worker_initialization_seconds,
                "simulation_worker_seconds": simulation_worker_seconds,
                "critical_worker_simulation_seconds": critical_worker_simulation_seconds,
                "executor_generation_wall_seconds": executor_generation_wall_seconds,
                "executor_construction_seconds": executor_construction_seconds,
                "executor_shutdown_seconds": executor_shutdown_seconds,
                "executor_scheduling_transfer_and_parent_residual_seconds": max(
                    0.0,
                    executor_generation_wall_seconds
                    - critical_worker_simulation_seconds
                    - block_checkpoint_seconds,
                ),
                "block_checkpoint_seconds": block_checkpoint_seconds,
                "execution_state_seconds": execution_state_seconds,
                **timings,
                "h2h_execution_seconds": h2h_execution_seconds,
                "final_block_authentication_seconds": final_block_authentication_seconds,
                "aggregate_publication_seconds": aggregate_publication_seconds,
                "completion_publication_seconds": completion_publication_seconds,
                "maximum_scheduled_attempts_per_chunk": (maximum_scheduled_attempts_per_chunk),
                "per_worker_attempts_per_second": per_worker_attempt_rates,
                "minimum_worker_attempts_per_second": (
                    per_worker_attempt_rates[0] if per_worker_attempt_rates else None
                ),
                "checkpoint_attempt_limit": chunk_games,
                "nonviable_blocks": sum(
                    str(row["completion_status"]) == "unresolved_nonviable"
                    for row in completed_records
                ),
                "reconciled_from": "authenticated_h2h_block_checkpoints",
            },
        )
    return H2HExecutionArtifacts(
        execution_state=state_path,
        order_counts=output,
        block_paths=block_paths,
    )


__all__ = [
    "DEFAULT_H2H_CHECKPOINT_ATTEMPT_LIMIT",
    "H2H_CONDITIONING",
    "H2H_METHOD_VERSION",
    "H2HExecutionArtifacts",
    "H2HChunkPlan",
    "H2HScheduleArtifacts",
    "POWER_METHOD_ID",
    "SCORE_TEST_ID",
    "execute_h2h_schedule",
    "h2h_method_contract",
    "implemented_score_test_power",
    "independent_score_planning_power",
    "plan_h2h_schedule",
    "plan_h2h_chunk",
]
