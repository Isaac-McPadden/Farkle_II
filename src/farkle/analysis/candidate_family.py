"""Freeze the canonical finite-grid family admitted to two-player H2H."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from farkle.analysis.trueskill_screening import (
    TRUESKILL_CONDITIONING,
    trueskill_method_contract,
)
from farkle.config import AppConfig, ArtifactScope
from farkle.protocols import CANDIDATE_CAP_POLICY, CANDIDATE_FAMILY_VERSION
from farkle.utils.artifact_contract import (
    ArtifactContractError,
    ArtifactSidecar,
    make_artifact_sidecar,
    validate_artifact_sidecar,
)
from farkle.utils.artifacts import (
    write_json_artifact_atomic,
    write_parquet_artifact_atomic,
)
from farkle.utils.authenticated_contract import load_authenticated_sidecar
from farkle.utils.frozen_h2h import contribution_science
from farkle.utils.release_identity import exact_direct_sources
from farkle.utils.scientific_identity import require_input_roles
from farkle.utils.scientific_invocation import stage_action
from farkle.utils.scientific_reuse import require_common_strategy_roster
from farkle.utils.stage_completion import (
    stage_done_path,
    stage_is_up_to_date,
    write_stage_done,
)
from farkle.utils.strategy_ids import (
    canonical_strategy_id,
    canonical_strategy_ids,
    require_strategy_id_field,
)

_WIN_RATE_OPERATIONS: Final = {"equal_k_mean", "declared_k_weighted_mean"}
_WIN_RATE_ORDER_METHOD: Final = "exact_attempted_win_ratio_numeric_id_v1"
_WIN_RATE_ORDER_COLUMNS: Final = {"score_order_position", "score_tied_rank"}


@dataclass(frozen=True)
class CandidateFamilyArtifacts:
    """Canonical candidate-membership table and immutable identity manifest."""

    membership: Path
    manifest: Path

    @property
    def all_paths(self) -> tuple[Path, Path]:
        """Return outputs in publication order."""

        return (self.membership, self.manifest)


@dataclass(frozen=True)
class _RankedContribution:
    """One complete method-level ranking with stable strategy identifiers."""

    ranks: dict[int, int]
    scores: dict[int, float]
    score_name: str
    sidecar: ArtifactSidecar
    tied_ranks: dict[int, int] | None = None

    @property
    def ordered(self) -> list[int]:
        """Return strategy identifiers in declared rank order."""

        return sorted(self.ranks, key=self.ranks.__getitem__)


def _strategy_key(value: object) -> int:
    """Return one canonical non-null integer strategy identifier."""

    return canonical_strategy_id(value)


def _configured_roots(cfg: AppConfig) -> tuple[int, ...]:
    """Resolve the declared one- or two-root execution contract."""

    if cfg.sim.seed_list is not None:
        roots = tuple(int(root) for root in cfg.sim.seed_list)
    else:
        roots = (int(cfg.sim.seed),)
    if len(roots) not in {1, 2} or len(set(roots)) != len(roots):
        raise ValueError(f"candidate freezing requires one or two distinct roots, found {roots}")
    return roots


def _validate_complete_support(frame: pd.DataFrame, *, label: str) -> None:
    if "complete_support" not in frame:
        raise ValueError(f"{label} contribution lacks complete_support")
    incomplete = frame.loc[~frame["complete_support"].astype(bool)]
    if not incomplete.empty:
        examples = incomplete["strategy"].map(_strategy_key).head(20).tolist()
        raise ValueError(f"{label} contribution contains incomplete configured support: {examples}")


def _rank_contribution(
    frame: pd.DataFrame,
    *,
    score_column: str,
    label: str,
    sidecar: ArtifactSidecar,
    declared_rank_column: str = "score_order_position",
    tied_rank_column: str | None = "score_tied_rank",
) -> _RankedContribution:
    """Validate one canonical contribution and return its complete rank mapping."""

    required = {"strategy", "complete_support", score_column, declared_rank_column}
    if tied_rank_column is not None:
        required.add(tied_rank_column)
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} contribution lacks columns: {missing}")
    _validate_complete_support(frame, label=label)
    ranked = frame.loc[:, sorted(required)].copy()
    ranked["strategy"] = ranked["strategy"].map(_strategy_key)
    if ranked["strategy"].duplicated().any():
        duplicates = ranked.loc[ranked["strategy"].duplicated(), "strategy"].tolist()
        raise ValueError(f"{label} contribution has duplicate strategies: {duplicates[:20]}")
    ranked[score_column] = pd.to_numeric(ranked[score_column], errors="raise")
    if not np.isfinite(ranked[score_column].to_numpy(dtype=float)).all():
        raise ValueError(f"{label} contribution contains non-finite scores")

    source_ranks = pd.to_numeric(ranked[declared_rank_column], errors="raise")
    expected = np.arange(1, len(ranked) + 1)
    if not np.array_equal(np.sort(source_ranks.to_numpy()), expected):
        raise ValueError(f"{label} source ranks must be unique contiguous integers")
    ranked = ranked.sort_values(declared_rank_column, kind="mergesort").reset_index(drop=True)
    if tied_rank_column is None:
        ordered_scores = ranked[score_column].to_numpy(dtype=float)
        if np.any(ordered_scores[:-1] < ordered_scores[1:]):
            raise ValueError(f"{label} source ranks disagree with descending scores")
        starts = np.r_[True, ordered_scores[1:] != ordered_scores[:-1]][: len(ordered_scores)]
        tied = np.maximum.accumulate(np.where(starts, expected, 0))
    else:
        tied = pd.to_numeric(ranked[tied_rank_column], errors="raise").to_numpy()
        starts = np.r_[True, tied[1:] != tied[:-1]][: len(tied)]
        if not np.array_equal(tied, np.maximum.accumulate(np.where(starts, expected, 0))):
            raise ValueError(f"{label} source tied ranks do not match contiguous score groups")
    strategies_array = ranked["strategy"].to_numpy()
    if np.any((tied[:-1] == tied[1:]) & (strategies_array[:-1] >= strategies_array[1:])):
        raise ValueError(f"{label} source ties must be ordered by ascending numeric strategy ID")

    strategies = ranked["strategy"].tolist()
    ranks = dict(zip(strategies, expected.tolist(), strict=True))
    scores = dict(zip(strategies, ranked[score_column].astype(float).tolist(), strict=True))
    return _RankedContribution(
        ranks=ranks,
        scores=scores,
        score_name=score_column,
        sidecar=sidecar,
        tied_ranks=dict(zip(strategies, tied.astype(int).tolist(), strict=True)),
    )


def _load_win_rate_contribution(
    path: Path,
    roots: tuple[int, ...],
) -> _RankedContribution:
    """Load the canonical combined-root or explicitly single-root contribution."""

    sidecar = validate_artifact_sidecar(path)
    if sidecar.operation not in _WIN_RATE_OPERATIONS:
        raise ArtifactContractError(
            f"win-rate contribution operation {sidecar.operation!r} is not canonical"
        )
    schema = pq.read_schema(path)
    require_strategy_id_field(schema, "strategy", context=str(path))
    if len(roots) == 2:
        if sidecar.scope != ArtifactScope.CROSS_SEED.value:
            raise ArtifactContractError(
                "two-root candidate freezing requires the cross_seed win-rate contribution"
            )
        if sidecar.seed_scope != "root_pair_stability":
            raise ArtifactContractError(
                "two-root candidate freezing requires root_pair_stability seed scope"
            )
        required = {
            "estimate_scope",
            "strategy",
            "across_k_score",
            "complete_support",
            *_WIN_RATE_ORDER_COLUMNS,
        }
        missing = sorted(required.difference(schema.names))
        if missing:
            raise ValueError(f"combined-root win-rate contribution lacks columns: {missing}")
        frame = pq.read_table(path, columns=sorted(required)).to_pandas()
        frame = frame.loc[frame["estimate_scope"].eq("combined_roots")].copy()
        if frame.empty:
            raise ValueError("combined-root win-rate contribution lacks combined_roots rows")
        return _rank_contribution(
            frame,
            score_column="across_k_score",
            label="win-rate",
            sidecar=sidecar,
        )

    if sidecar.scope != ArtifactScope.ACROSS_K.value:
        raise ArtifactContractError(
            "single-root candidate freezing requires the across_k win-rate contribution"
        )
    required = {"strategy", "equal_k_score", "complete_support", *_WIN_RATE_ORDER_COLUMNS}
    missing = sorted(required.difference(schema.names))
    if missing:
        raise ValueError(f"single-root win-rate contribution lacks columns: {missing}")
    frame = pq.read_table(path, columns=sorted(required)).to_pandas()
    return _rank_contribution(
        frame,
        score_column="equal_k_score",
        label="win-rate",
        sidecar=sidecar,
    )


def _load_trueskill_contribution(path: Path, roots: tuple[int, ...]) -> _RankedContribution:
    """Load the screening-only complete-root/k TrueSkill contribution."""

    expected_seed_scope = "both_roots_combined" if len(roots) == 2 else "single_root"
    sidecar = validate_artifact_sidecar(
        path,
        expected={
            "scope": ArtifactScope.ACROSS_K.value,
            "operation": "equal_root_k_percentile_mean",
            "seed_scope": expected_seed_scope,
            "conditioning": TRUESKILL_CONDITIONING,
            "method_contract": trueskill_method_contract("equal_root_k_percentile_mean"),
        },
    )
    required = {
        "strategy",
        "mean_percentile_rank",
        "candidate_contribution_rank",
        "complete_support",
    }
    schema = pq.read_schema(path)
    require_strategy_id_field(schema, "strategy", context=str(path))
    missing = sorted(required.difference(schema.names))
    if missing:
        raise ValueError(f"TrueSkill contribution lacks columns: {missing}")
    frame = pq.read_table(path, columns=sorted(required)).to_pandas()
    return _rank_contribution(
        frame,
        score_column="mean_percentile_rank",
        label="TrueSkill",
        sidecar=sidecar,
        declared_rank_column="candidate_contribution_rank",
        tied_rank_column=None,
    )


def _top_set(contribution: _RankedContribution, cutoff: int) -> set[int]:
    return {strategy for strategy, rank in contribution.ranks.items() if rank <= cutoff}


def _family_at_cutoffs(
    win_rate: _RankedContribution,
    trueskill: _RankedContribution,
    cutoffs: dict[str, int],
    protected: set[int],
) -> set[int]:
    return (
        _top_set(win_rate, cutoffs["win_rate"])
        | _top_set(trueskill, cutoffs["trueskill"])
        | protected
    )


def _contract_family(
    *,
    win_rate: _RankedContribution,
    trueskill: _RankedContribution,
    contribution_size: int,
    candidate_cap: int | None,
    protected: set[int],
) -> tuple[set[int], dict[str, int], dict[str, int], list[dict[str, Any]], dict[int, int]]:
    """Apply simultaneous method-tail contraction and retain removal provenance."""

    initial_cutoffs = {
        "win_rate": min(contribution_size, len(win_rate.ranks)),
        "trueskill": min(contribution_size, len(trueskill.ranks)),
    }
    cutoffs = dict(initial_cutoffs)
    family = _family_at_cutoffs(win_rate, trueskill, cutoffs, protected)
    history: list[dict[str, Any]] = [
        {
            "round": 0,
            "win_rate_cutoff": cutoffs["win_rate"],
            "trueskill_cutoff": cutoffs["trueskill"],
            "family_size": len(family),
            "removed": [],
        }
    ]
    removal_round: dict[int, int] = {}
    if candidate_cap is not None and len(protected) > candidate_cap:
        raise ValueError(
            "head2head.candidate_cap is smaller than the protected control and "
            f"diagnostic family ({candidate_cap} < {len(protected)})"
        )
    round_index = 0
    while candidate_cap is not None and len(family) > candidate_cap:
        if cutoffs["win_rate"] == 0 and cutoffs["trueskill"] == 0:
            raise RuntimeError("candidate cap contraction cannot reduce the protected family")
        previous = family
        cutoffs = {method: max(0, cutoff - 1) for method, cutoff in cutoffs.items()}
        family = _family_at_cutoffs(win_rate, trueskill, cutoffs, protected)
        round_index += 1
        removed = sorted(previous.difference(family))
        removal_round.update(dict.fromkeys(removed, round_index))
        history.append(
            {
                "round": round_index,
                "win_rate_cutoff": cutoffs["win_rate"],
                "trueskill_cutoff": cutoffs["trueskill"],
                "family_size": len(family),
                "removed": removed,
            }
        )
    if len(family) < 2:
        raise ValueError(
            f"frozen H2H candidate family needs at least two strategies, found {len(family)}"
        )
    return family, initial_cutoffs, cutoffs, history, removal_round


def _overlap_summary(left: set[int], right: set[int]) -> dict[str, int | float]:
    intersection = left & right
    union = left | right
    smaller = min(len(left), len(right))
    return {
        "win_rate_count": len(left),
        "trueskill_count": len(right),
        "intersection_count": len(intersection),
        "union_count": len(union),
        "jaccard": len(intersection) / len(union) if union else 1.0,
        "overlap_coefficient": len(intersection) / smaller if smaller else 1.0,
    }


def _family_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _family_identity(
    cfg: AppConfig,
    candidates: list[int],
    source_identity: dict[str, Any],
    initial_cutoffs: dict[str, int],
    final_cutoffs: dict[str, int],
) -> dict[str, Any]:
    return {
        "candidate_family_version": CANDIDATE_FAMILY_VERSION,
        "source_identity_version": 2,
        "candidates": candidates,
        "source_identity": source_identity,
        "contribution_size": cfg.screening.candidate_contribution_size,
        "candidate_cap": cfg.head2head.candidate_cap,
        "candidate_cap_policy": CANDIDATE_CAP_POLICY,
        "initial_cutoffs": initial_cutoffs,
        "final_cutoffs": final_cutoffs,
        "controls": sorted({_strategy_key(value) for value in cfg.screening.controls}),
        "mandatory_diagnostics": sorted(
            {_strategy_key(value) for value in cfg.screening.mandatory_diagnostics}
        ),
    }


def verify_family_identity(cfg: AppConfig, manifest: dict[str, Any]) -> None:
    expected = _family_identity(
        cfg,
        manifest["candidates"],
        manifest["source_identity"],
        manifest["initial_cutoffs"],
        manifest["final_cutoffs"],
    )
    if (
        any(manifest[key] != value for key, value in expected.items())
        or _family_hash(expected) != manifest["family_hash"]
    ):
        raise ValueError(
            "frozen candidate family differs from its authenticated scientific definition"
        )


def _admission_reasons(
    strategy: int,
    *,
    win_set: set[int],
    trueskill_set: set[int],
    controls: set[int],
    diagnostics: set[int],
) -> list[str]:
    reasons: list[str] = []
    if strategy in win_set:
        reasons.append("win_rate_contribution")
    if strategy in trueskill_set:
        reasons.append("trueskill_contribution")
    if strategy in controls:
        reasons.append("configured_control")
    if strategy in diagnostics:
        reasons.append("mandatory_diagnostic")
    return reasons


def _membership_frame(
    *,
    win_rate: _RankedContribution,
    trueskill: _RankedContribution,
    family: set[int],
    initial_cutoffs: dict[str, int],
    final_cutoffs: dict[str, int],
    controls: set[int],
    diagnostics: set[int],
    removal_round: dict[int, int],
    contraction_rounds: int,
    family_hash: str,
) -> pd.DataFrame:
    population = sorted(set(win_rate.ranks) | set(trueskill.ranks))
    initial_win = _top_set(win_rate, initial_cutoffs["win_rate"])
    initial_ts = _top_set(trueskill, initial_cutoffs["trueskill"])
    final_win = _top_set(win_rate, final_cutoffs["win_rate"])
    final_ts = _top_set(trueskill, final_cutoffs["trueskill"])
    rows: list[dict[str, Any]] = []
    for strategy in population:
        initial_reasons = _admission_reasons(
            strategy,
            win_set=initial_win,
            trueskill_set=initial_ts,
            controls=controls,
            diagnostics=diagnostics,
        )
        final_reasons = _admission_reasons(
            strategy,
            win_set=final_win,
            trueskill_set=final_ts,
            controls=controls,
            diagnostics=diagnostics,
        )
        rows.append(
            {
                "strategy": strategy,
                "win_rate_rank": win_rate.ranks.get(strategy),
                "win_rate_tied_rank": (win_rate.tied_ranks or win_rate.ranks).get(strategy),
                "win_rate_score": win_rate.scores.get(strategy),
                "trueskill_rank": trueskill.ranks.get(strategy),
                "trueskill_tied_rank": (trueskill.tied_ranks or trueskill.ranks).get(strategy),
                "trueskill_mean_percentile": trueskill.scores.get(strategy),
                "scored_by_both_methods": strategy in win_rate.ranks
                and strategy in trueskill.ranks,
                "initial_win_rate_contribution": strategy in initial_win,
                "initial_trueskill_contribution": strategy in initial_ts,
                "initial_shared_contribution": strategy in initial_win and strategy in initial_ts,
                "configured_control": strategy in controls,
                "mandatory_diagnostic": strategy in diagnostics,
                "protected": strategy in controls or strategy in diagnostics,
                "initial_family": bool(initial_reasons),
                "final_win_rate_contribution": strategy in final_win,
                "final_trueskill_contribution": strategy in final_ts,
                "final_shared_contribution": strategy in final_win and strategy in final_ts,
                "final_family": strategy in family,
                "removed_by_cap": strategy in removal_round,
                "removal_round": removal_round.get(strategy),
                "cap_contraction_rounds": contraction_rounds,
                "initial_admission_reasons": json.dumps(initial_reasons),
                "final_admission_reasons": json.dumps(final_reasons),
                "family_hash": family_hash,
            }
        )
    frame = pd.DataFrame(rows)
    frame["strategy"] = canonical_strategy_ids(
        frame["strategy"],
        context="candidate family strategy",
    )
    for column in (
        "win_rate_rank",
        "win_rate_tied_rank",
        "trueskill_rank",
        "trueskill_tied_rank",
        "removal_round",
    ):
        frame[column] = frame[column].astype("Int64")
    return frame


def _default_win_rate_path(cfg: AppConfig, roots: tuple[int, ...]) -> Path:
    if len(roots) == 2:
        return cfg.root_combined_performance_across_k_path()
    return cfg.performance_across_k_path()


@stage_action("candidate_freeze", also=())
def freeze_h2h_candidate_family(
    cfg: AppConfig,
    *,
    win_rate_path: Path | None = None,
    trueskill_path: Path | None = None,
    force: bool = False,
) -> CandidateFamilyArtifacts:
    """Freeze one balanced union of canonical win-rate and TrueSkill contributions."""

    roots = _configured_roots(cfg)
    win_path = win_rate_path or _default_win_rate_path(cfg, roots)
    ts_path = trueskill_path or cfg.trueskill_candidate_contribution_path()
    sources = [win_path, ts_path]
    missing = [path for path in sources if not path.exists()]
    if missing:
        raise FileNotFoundError(f"canonical candidate contributions are missing: {missing}")
    require_common_strategy_roster(cfg, sources)
    artifacts = CandidateFamilyArtifacts(
        membership=cfg.h2h_candidate_family_path(),
        manifest=cfg.h2h_candidate_family_manifest_path(),
    )
    done = stage_done_path(cfg.stage_dir("candidate_freeze"), "candidate_freeze")
    if (
        not force
        and stage_is_up_to_date(
            done,
            inputs=sources,
            outputs=list(artifacts.all_paths),
            cfg=cfg,
            stage="candidate_freeze",
            sidecar_artifacts=list(artifacts.all_paths),
        )
        and exact_direct_sources(artifacts.membership, sources)
        and exact_direct_sources(artifacts.manifest, sources)
    ):
        return artifacts

    win_rate = _load_win_rate_contribution(win_path, roots)
    trueskill = _load_trueskill_contribution(ts_path, roots)
    controls = {_strategy_key(strategy) for strategy in cfg.screening.controls}
    diagnostics = {_strategy_key(strategy) for strategy in cfg.screening.mandatory_diagnostics}
    protected = controls | diagnostics
    scored_population = set(win_rate.ranks) | set(trueskill.ranks)
    missing_protected = sorted(protected.difference(scored_population))
    if missing_protected:
        raise ValueError(
            "protected H2H strategies are absent from both canonical contributions: "
            f"{missing_protected}"
        )

    family, initial_cutoffs, final_cutoffs, history, removal_round = _contract_family(
        win_rate=win_rate,
        trueskill=trueskill,
        contribution_size=cfg.screening.candidate_contribution_size,
        candidate_cap=cfg.head2head.candidate_cap,
        protected=protected,
    )
    initial_win = _top_set(win_rate, initial_cutoffs["win_rate"])
    initial_ts = _top_set(trueskill, initial_cutoffs["trueskill"])
    final_win = _top_set(win_rate, final_cutoffs["win_rate"])
    final_ts = _top_set(trueskill, final_cutoffs["trueskill"])
    candidates = sorted(family)
    pair_count = len(candidates) * (len(candidates) - 1) // 2
    source_identity = {}
    for role, path in (("win_rate", win_path), ("trueskill", ts_path)):
        authenticated = load_authenticated_sidecar(path)
        source_identity[role] = contribution_science(path, authenticated)
    require_input_roles(
        cfg, "candidate_freeze", {f"{role}_contribution" for role in source_identity}
    )
    identity = _family_identity(cfg, candidates, source_identity, initial_cutoffs, final_cutoffs)
    family_hash = _family_hash(identity)
    admission_counts = {
        "win_rate_only": len((final_win - final_ts) & family),
        "trueskill_only": len((final_ts - final_win) & family),
        "shared_methods": len(final_win & final_ts & family),
        "protected_without_final_method_contribution": len(
            protected.difference(final_win | final_ts)
        ),
    }
    manifest: dict[str, Any] = {
        **identity,
        "family_hash": family_hash,
        "source_paths": {
            "win_rate": str(win_path),
            "trueskill": str(ts_path),
        },
        "candidate_count": len(candidates),
        "win_rate_order_method": _WIN_RATE_ORDER_METHOD,
        "root_seeds": list(roots),
        "single_root_execution": len(roots) == 1,
        "cutoff_rounds": len(history) - 1,
        "cutoff_history": history,
        "initial_overlap": _overlap_summary(initial_win, initial_ts),
        "final_overlap": _overlap_summary(final_win, final_ts),
        "admission_counts": admission_counts,
        "projected_workload": {
            "unordered_pair_count": pair_count,
            "root_count": len(roots),
            "seat_order_blocks": pair_count * len(roots) * 2,
            "selfplay_root_blocks": len(candidates) * len(roots),
            "game_allocation_status": "pending_power_plan",
        },
        "interpretation": (
            "Finite-grid H2H family frozen before scheduling; source ranks are screening "
            "contributions, not inferential H2H order."
        ),
    }
    membership = _membership_frame(
        win_rate=win_rate,
        trueskill=trueskill,
        family=family,
        initial_cutoffs=initial_cutoffs,
        final_cutoffs=final_cutoffs,
        controls=controls,
        diagnostics=diagnostics,
        removal_round=removal_round,
        contraction_rounds=len(history) - 1,
        family_hash=family_hash,
    )
    seed_scope = "both_roots_combined" if len(roots) == 2 else "single_root"
    common: dict[str, Any] = {
        "producer": "candidate_family",
        "scope": ArtifactScope.H2H_2P,
        "source_scope": win_rate.sidecar.scope,
        "operation": "candidate_family_freeze",
        "method_contract": {
            "kind": "operation",
            "procedure": "candidate_family_freeze",
            "parameters": {"win_rate_order_method": _WIN_RATE_ORDER_METHOD},
        },
        "weighted_quantity": "candidate_membership",
        "support_count_role": "canonical_source_rank",
        "uncertainty_method": "not_applicable",
        "replication_unit": "strategy_configuration",
        "conditioning": "finite_grid_screening_selection",
        "source_artifacts": sources,
        "grouping_keys": ["strategy"],
        "player_counts": [2],
        "required_player_counts": [2],
        "missing_cell_policy": "fail",
        "seed_scope": seed_scope,
    }
    membership_sidecar = make_artifact_sidecar(
        cfg,
        artifacts.membership,
        consistency_columns=membership.columns.tolist(),
        **common,
    )
    write_parquet_artifact_atomic(
        pa.Table.from_pandas(membership, preserve_index=False),
        artifacts.membership,
        sidecar=membership_sidecar,
        codec=cfg.parquet_codec,
    )
    manifest_sidecar = make_artifact_sidecar(
        cfg,
        artifacts.manifest,
        consistency_columns=list(manifest),
        **common,
    )
    write_json_artifact_atomic(
        manifest,
        artifacts.manifest,
        sidecar=manifest_sidecar,
    )
    write_stage_done(
        done,
        inputs=sources,
        outputs=list(artifacts.all_paths),
        cfg=cfg,
        stage="candidate_freeze",
        sidecar_artifacts=list(artifacts.all_paths),
    )
    return artifacts


__all__ = ["CandidateFamilyArtifacts", "freeze_h2h_candidate_family"]
