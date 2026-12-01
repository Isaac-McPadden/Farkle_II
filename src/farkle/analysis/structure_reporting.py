"""Sidecar-gated canonical reporting for screening, H2H, and stability evidence."""

from __future__ import annotations

import json
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from farkle.analysis.h2h_inference import CONCLUSION_FLAGS, validate_pair_conclusions
from farkle.analysis.performance import _RANK_METHOD, _pareto_membership
from farkle.config import AppConfig, ArtifactScope
from farkle.orchestration.profile_metadata import resolved_profile_metadata
from farkle.utils.artifact_contract import (
    ArtifactSidecar,
    make_artifact_sidecar,
    validate_artifact_sidecar,
    write_artifact_with_sidecar_atomic,
)
from farkle.utils.artifacts import write_json_artifact_atomic
from farkle.utils.stage_completion import stage_done_path, stage_is_up_to_date, write_stage_done

_PERFORMANCE_OPERATIONS: Final = {"equal_k_mean", "declared_k_weighted_mean"}
STRUCTURE_REPORT_CONTRACT_VERSION: Final = 11
_STATISTICAL_INTERPRETATION_VERSION: Final = 1
_TRUESKILL_INTERPRETATION: Final = {
    "placements": "TrueSkill updates use official ordinal placements in completed games. "
    "Original seat order resolves equal losing scores.",
    "sigma": "TrueSkill sigma is uncertainty in the model state.",
    "heldout_predictions": "Held-out softmax(mu / beta) uses the rating means alone. "
    "It is a heuristic score, with no calibrated win-probability interpretation.",
}


def _rng_evidence_summary(
    cfg: AppConfig, roots: tuple[int, ...]
) -> tuple[list[dict[str, Any]], list[Path]]:
    from farkle.orchestration.seed_utils import base_results_dir, resolve_results_dir

    summaries, sources = [], []
    for root in roots:
        folder = cfg.root_input_stage_folder("rng_diagnostics")
        if folder is None:
            raise ValueError("required RNG evidence stage is absent")
        directory = (
            cfg.rng_input_path(".")
            if len(roots) == 1
            else resolve_results_dir(base_results_dir(cfg), root)
            / cfg.io.analysis_subdir
            / folder
            / "diagnostics"
        )
        paths = [
            directory / name
            for name in (
                "preflight_evidence.json",
                "monitor_coverage.json",
                "production_monitor.parquet",
            )
        ]
        for path in paths:
            validate_artifact_sidecar(path, expected={"operation": "first_release_rng_evidence"})
        preflight, coverage = (json.loads(path.read_text(encoding="utf-8")) for path in paths[:2])
        if any(
            p["root_seed"] != root or p["required_ks"] != sorted(set(cfg.sim.n_players_list))
            for p in (preflight, coverage)
        ):
            raise ValueError("required RNG evidence has incompatible root/k coverage")
        summaries.append(
            {
                "root_seed": root,
                "preflight_status": preflight["status"],
                "monitor_status": coverage["status"],
                "coverage_complete": coverage["coverage_complete"],
                "warning_count": coverage["statistical_warning_count"],
                "check_opportunities": coverage["check_opportunities"],
                "exhaustive_status": coverage["exhaustive_status"],
                "limits": coverage["applicability"]["blind_spots"],
            }
        )
        sources.extend(paths)
    return summaries, sources


def _read_json(path: Path, *, operation: str) -> tuple[dict[str, Any], ArtifactSidecar]:
    sidecar = validate_artifact_sidecar(path, expected={"operation": operation})
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"report input {path} must contain a JSON object")
    return payload, sidecar


def _read_frame(path: Path, *, operation: str) -> tuple[pd.DataFrame, ArtifactSidecar]:
    sidecar = validate_artifact_sidecar(path, expected={"operation": operation})
    return pq.read_table(path).to_pandas(), sidecar


def _roots(cfg: AppConfig) -> tuple[int, ...]:
    roots = tuple(int(root) for root in (cfg.sim.seed_list or [cfg.sim.seed]))
    if len(roots) not in {1, 2}:
        raise ValueError(f"reporting requires one or two roots, found {roots}")
    return roots


def _structure_reporting_freshness_key(cfg: AppConfig) -> dict[str, object]:
    """Bind the machine-readable report schema to lifecycle freshness."""

    return {
        **cfg.freshness_key(),
        "structure_report_contract_version": STRUCTURE_REPORT_CONTRACT_VERSION,
        "profile": asdict(cfg.profile),
    }


def _performance_source(cfg: AppConfig, roots: tuple[int, ...]) -> Path:
    return (
        cfg.root_combined_performance_across_k_path()
        if len(roots) == 2
        else cfg.performance_across_k_path()
    )


def _performance_frame(
    path: Path,
    roots: tuple[int, ...],
) -> tuple[pd.DataFrame, ArtifactSidecar, str]:
    sidecar = validate_artifact_sidecar(path)
    if sidecar.operation not in _PERFORMANCE_OPERATIONS:
        raise ValueError(f"report performance operation {sidecar.operation!r} is not canonical")
    if len(roots) == 2 and sidecar.scope != ArtifactScope.CROSS_SEED.value:
        raise ValueError("two-root report requires cross_seed performance")
    if len(roots) == 1 and sidecar.scope != ArtifactScope.ACROSS_K.value:
        raise ValueError("single-root report requires across_k performance")
    frame = pq.read_table(path).to_pandas()
    if len(roots) == 2:
        frame = frame.loc[frame["estimate_scope"].eq("combined_roots")].copy()
        score_column = "across_k_score"
    else:
        score_column = "equal_k_score"
    frame["strategy"] = frame["strategy"].astype(str)
    if frame.empty or frame["strategy"].duplicated().any():
        raise ValueError("report performance requires one nonempty row per strategy")
    if not frame["complete_support"].astype(bool).all():
        raise ValueError("report performance refuses incomplete configured k support")
    if not {"score_order_position", "score_tied_rank"}.issubset(frame.columns):
        raise ValueError("report performance lacks canonical score ranks")
    return frame, sidecar, score_column


def _by_k_vectors(
    cfg: AppConfig,
    roots: tuple[int, ...],
    player_counts: list[int],
) -> tuple[dict[str, list[Fraction]], list[Path], list[dict[str, Any]]]:
    values: dict[str, list[Fraction]] = {}
    sources: list[Path] = []
    safety_cells: list[dict[str, Any]] = []
    for k in player_counts:
        path = (
            cfg.root_combined_performance_by_k_path(k)
            if len(roots) == 2
            else cfg.performance_by_k_path(k)
        )
        expected_operation = (
            "within_k_exposure_combination"
            if len(roots) == 2
            else "aggregate_performance_by_strategy"
        )
        frame, _sidecar = _read_frame(path, operation=expected_operation)
        sources.append(path)
        safety_source = frame.copy()
        if "estimate_scope" not in safety_source:
            safety_source["estimate_scope"] = f"root_{int(safety_source['root_seed'].iloc[0])}"
        for (scope, root_seed), cell in safety_source.groupby(
            ["estimate_scope", "root_seed"], dropna=False, sort=True
        ):
            root_seed_raw = cast(Any, root_seed)
            attempted_exposures = int(cell["raw_attempted_exposures"].sum())
            completed_exposures = int(cell["raw_completed_exposures"].sum())
            safety_exposures = int(cell["raw_safety_limit_exposures"].sum())
            if any(
                value % k for value in (attempted_exposures, completed_exposures, safety_exposures)
            ):
                raise ValueError(f"root/k safety exposure counts are not divisible by k={k}")
            games_attempted = attempted_exposures // k
            games_completed = completed_exposures // k
            games_safety_limit = safety_exposures // k
            if games_attempted != games_completed + games_safety_limit:
                raise ValueError("report safety counts violate attempted-game conservation")
            completion_rate = games_completed / games_attempted if games_attempted else None
            safety_cells.append(
                {
                    "estimate_scope": str(scope),
                    "root_seed": None if pd.isna(root_seed_raw) else int(root_seed_raw),
                    "k": k,
                    "games_attempted": games_attempted,
                    "games_completed": games_completed,
                    "games_safety_limit": games_safety_limit,
                    "declared_chance_benchmark": 1.0 / k,
                    "completion_game_rate": completion_rate,
                    "completion_rate_divided_by_k": (
                        completion_rate / k if completion_rate is not None else None
                    ),
                    "safety_limit_game_rate": (
                        games_safety_limit / games_attempted if games_attempted else None
                    ),
                    "strategy_rate_artifact": str(path),
                    "marginal_interval_status_counts": {
                        str(status): int(count)
                        for status, count in cell["attempted_win_interval_status"]
                        .value_counts()
                        .items()
                    },
                    "batch_precision_status_counts": {
                        str(status): int(count)
                        for status, count in cell["batch_precision_status"].value_counts().items()
                    },
                }
            )
        if len(roots) == 2:
            frame = frame.loc[frame["estimate_scope"].eq("combined_roots")].copy()
        frame["strategy"] = frame["strategy"].astype(str)
        if frame["strategy"].duplicated().any():
            raise ValueError(f"per-k report evidence contains duplicate strategies for k={k}")
        for strategy, wins, exposures in frame[
            ["strategy", "raw_wins", "raw_attempted_exposures"]
        ].itertuples(index=False, name=None):
            if exposures <= 0:
                raise ValueError(f"per-k report has no exposure for strategy {strategy}, k={k}")
            values.setdefault(strategy, []).append(
                Fraction(int(wins), int(exposures)) - Fraction(1, k)
            )
    incomplete = {
        strategy: len(vector)
        for strategy, vector in values.items()
        if len(vector) != len(player_counts)
    }
    if incomplete:
        raise ValueError(f"per-k report evidence lacks complete support: {incomplete}")
    return values, sources, safety_cells


def _robustness(
    vectors: dict[str, list[Fraction]], player_counts: list[int] | None = None
) -> dict[str, Any]:
    strategies = sorted(vectors, key=int)
    ids = np.asarray([int(strategy) for strategy in strategies], dtype=np.int64)
    matrix = np.asarray([vectors[strategy] for strategy in strategies], dtype=object)
    pareto = [
        strategy
        for strategy, member in zip(strategies, _pareto_membership(matrix, ids), strict=True)
        if member
    ]
    minima = {strategy: min(values) for strategy, values in vectors.items()}
    maximin_leader = min(strategies, key=lambda strategy: (-minima[strategy], int(strategy)))
    return {
        "pareto_members": pareto,
        "pareto_member_count": len(pareto),
        "maximin_descriptive_leader": maximin_leader,
        "maximin_value": float(minima[maximin_leader]),
        "per_k_specialists": [
            {
                "k": player_counts[index] if player_counts is not None else index,
                "strategies": [
                    strategy
                    for strategy, value in zip(strategies, column, strict=True)
                    if value == best
                ],
                "chance_delta": float(best),
            }
            for index, column in enumerate(matrix.T)
            for best in (max(column),)
        ],
        "interpretation": "pareto_membership_and_maximin_are_distinct_descriptive_summaries",
    }


def _screening_leaders(performance: pd.DataFrame, score_column: str) -> tuple[list[str], float]:
    leaders = performance.loc[performance["score_tied_rank"].eq(1)].sort_values(
        "score_order_position"
    )
    return leaders["strategy"].astype(str).tolist(), float(leaders[score_column].iloc[0])


def _normalized_weights(sidecar: ArtifactSidecar, player_counts: list[int]) -> dict[str, float]:
    if sidecar.k_weights is None:
        equal = 1.0 / len(player_counts)
        return {str(k): equal for k in player_counts}
    weights = {str(k): float(sidecar.k_weights[str(k)]) for k in player_counts}
    total = sum(weights.values())
    return {key: value / total for key, value in weights.items()}


def _records(frame: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in cast(list[dict[str, Any]], frame[columns].to_dict(orient="records")):
        row: dict[str, Any] = {}
        for key, value in raw.items():
            if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
                row[key] = None
            elif isinstance(value, np.generic):
                row[key] = value.item()
            else:
                row[key] = value
        rows.append(row)
    return rows


def _tournament_stability_summary(
    rank: pd.DataFrame,
    inclusion: pd.DataFrame,
) -> dict[str, Any]:
    """Build the explicitly descriptive fixed-design report section."""

    return {
        "available": True,
        "interpretation": "fixed_design_descriptive_reproducibility_with_monte_carlo_precision",
        "rank_summary": _records(rank, rank.columns.tolist())[0],
        "root_specific_bootstrap_top_n_inclusion": _records(
            inclusion,
            [
                "root_seed",
                "strategy",
                "top_n_size",
                "bootstrap_top_n_inclusion_frequency",
            ],
        ),
    }


def _cycle_records(cycles: pd.DataFrame) -> list[dict[str, Any]]:
    if cycles.empty:
        return []
    groups = cycles.drop_duplicates(["graph_type", "cycle_group"])
    columns = [
        "graph_type",
        "cycle_group",
        "cycle_size",
        "members_json",
        "strongest_internal_practical_winner",
        "strongest_internal_practical_loser",
        "strongest_internal_practical_distance",
        "weakest_internal_practical_winner",
        "weakest_internal_practical_loser",
        "weakest_internal_practical_distance",
        "representative_shortest_cycle_json",
    ]
    output = _records(groups, columns)
    for row in output:
        row["members"] = json.loads(str(row.pop("members_json")))
        row["representative_shortest_cycle"] = json.loads(
            str(row.pop("representative_shortest_cycle_json"))
        )
    return output


def _claim_lines(report: dict[str, Any]) -> list[str]:
    h2h = report["h2h"]
    robustness = report["robustness"]
    lines = [
        "Observed tournament leaders have the highest chance-adjusted attempted-win scores "
        "against the configured tournament mixture. H2H conclusions describe direct "
        "two-player evidence among the frozen finalists.",
        f"Pareto membership contains {robustness['pareto_member_count']} strategy configurations.",
        (f"The separate maximin descriptive leader is {robustness['maximin_descriptive_leader']}."),
    ]
    if not report["profile"]["production_eligible"]:
        lines.insert(
            0,
            "This run does not qualify for production use. Its results remain development evidence.",
        )
    if h2h["unresolved_pair_count"]:
        lines.append(f"{h2h['unresolved_pair_count']} finalist comparisons remain unresolved.")
    if h2h["operationally_nonviable_candidates"]:
        lines.append(
            "Operationally nonviable frozen finalists (retained with no affected "
            f"dominance/equivalence claims): {h2h['operationally_nonviable_candidates']}."
        )
    if h2h["cycle_group_count"]:
        lines.append(f"{h2h['cycle_group_count']} directed cycle groups remain explicit.")
    if h2h["equivalent_pair_count"]:
        lines.append(
            f"{h2h['equivalent_pair_count']} comparisons satisfy the configured equivalence rule: "
            f"equivalent within +/-{100 * h2h['delta_equivalence']:g} percentage points of "
            "50% balanced win probability, conditional on completed games."
        )
    unique = h2h["unique_best"]
    if unique is not None and h2h["unique_best_claim_permitted"]:
        lines.append(
            f"Unique best among the frozen two-player finalists: {unique}, by direct practical "
            "dominance over every other finalist."
        )
    elif unique is not None:
        lines.append(
            f"The external two-player finalist diagnostic has direct practical dominator {unique}; "
            "this is not a unique-best claim for the configured multi-k performance estimand."
        )
    else:
        lines.append("No unique-best claim is permitted by the direct-dominance rule.")
    return lines


def _h2h_method_notes(cfg: AppConfig, plan: dict[str, Any]) -> list[str]:
    h = cfg.head2head
    tolerance = (
        f"The configured equivalence tolerance is +/-{100 * h.delta_equivalence:g} percentage points "
        "of 50% balanced win probability. Both simultaneous effect bounds must be strictly "
        "inside that tolerance; equality at a boundary does not establish equivalence."
        if h.delta_equivalence is not None
        else "Equivalence reporting is disabled."
    )
    return [
        f"The planner targets {100 * plan['target_power']:g}% rejection power for the zero-advantage "
        f"null at a balanced-win effect of {100 * plan['target_effect']:g} percentage points, under "
        "the declared seat scenarios and achieved completed-game support. This is not power "
        "to establish practical dominance or equivalence, nor post-hoc power from the observed effect.",
        f"The Holm family-wise error level for superiority is nominal at {100 * plan['family_alpha']:g}%. "
        "The Bonferroni simultaneous bounds have nominal family coverage under the score-test model. "
        "They determine equivalence independently of Holm rejection. "
        "No single joint family-wise guarantee over all superiority and equivalence declarations is asserted.",
        tolerance,
        "The initial +/-3 percentage-point tolerance is a user-declared compromise between "
        "resolving small differences and simulation cost, not a universal negligible-effect definition. "
        "Any nondefault configured tolerance above replaces that initial value.",
        "Statistical advantage and equivalence may both hold. All conclusions are conditional on "
        "completed games and require viable support. Pairwise equivalence is not transitive; "
        "equivalent links are never merged into an all-equivalent group.",
        "Smaller planning effects generally need approximately inverse-square more games under "
        "comparable conditions; workload claims use the actual frozen planner counts. Changing only "
        "the equivalence margin changes classification, not target sample size. Code/config freshness "
        "may still invalidate saved artifacts; automatic reuse is not promised. No extra games are "
        "scheduled to force an equivalence conclusion.",
        "Unresolved means no statistical advantage, practical dominance, or equivalence conclusion. "
        "Nonviability is reported separately. Display classes append '_and_equivalent' when both "
        "a directional conclusion and equivalence hold; independent flags are authoritative.",
    ]


def _tournament_benchmark_lines(cells: list[dict[str, Any]]) -> list[str]:
    def percent(value: float | None) -> str:
        return "Unavailable" if value is None else f"{value:.2%}"

    return [
        "",
        "## Tournament win rates and benchmarks",
        "",
        "Attempted win probability uses wins divided by attempted player-game exposures. "
        "Every participant in a safety stop records a loss. The completed-game rate uses "
        "completed exposures only and is labeled separately in the strategy rate artifacts.",
        "",
        "The declared chance benchmark is 1/k. The population mean attempted win rate is "
        "the completion rate divided by k because each completed game contributes exactly one win.",
        "",
        "| Scope | k | Attempts | Completed | Safety stops | Declared 1/k | Completion rate | Completion rate / k | Strategy rates |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        *[
            f"| {cell['estimate_scope']} | {cell['k']} | {cell['games_attempted']} | "
            f"{cell['games_completed']} | {cell['games_safety_limit']} | "
            f"{percent(cell['declared_chance_benchmark'])} | {percent(cell['completion_game_rate'])} | "
            f"{percent(cell['completion_rate_divided_by_k'])} | "
            f"[Artifact](<{Path(cell['strategy_rate_artifact']).as_posix()}>) |"
            for cell in cells
        ],
        "",
        "Qualified single-strategy, single-root, single-k attempted win rates have pointwise "
        "95% exact binomial intervals. Combined estimates and joint batch resampling are "
        "descriptive diagnostics. Unavailable precision is recorded separately from observed "
        "zero wins and missing exposure.",
        "",
        "Tournament positions compare exact weighted win ratios. Fixed-size selection and display "
        "break exact ties by ascending numeric strategy ID. Shared ranks preserve ties in agreement statistics.",
    ]


def render_markdown(report: dict[str, Any]) -> str:
    """Render deterministic claim language from a machine-readable report."""

    support = report["support"]
    profile = report["profile"]
    family = report["candidate_family"]
    h2h = report["h2h"]
    lines = [
        "# Structure analysis report",
        "",
        "This report is conditional on the simulated finite strategy grid.",
        (
            "This run does not qualify for production use; results remain development evidence."
            if not profile["production_eligible"]
            else (
                "The configuration meets the production design requirements. Release "
                "eligibility is determined separately by the final authenticated audit."
            )
        ),
        "",
        "## Contract",
        "",
        f"- Run purpose: `{profile['purpose']}`",
        f"- Reduced resolution: `{profile['reduced_resolution']}`",
        f"- Production configuration eligible: `{profile['production_eligible']}`",
        f"- Production qualification: `{profile['production_qualification']}`",
        f"- Production ineligibility reasons: `{profile['production_ineligibility_reasons']}`",
        "- Final release audit and eligibility: see `pipeline_health.json` (`release_audit`).",
        f"- Configured resolution: `{profile['configured_resolution']}`",
        f"- Resolved workload by k: `{profile['workload_by_k']}`",
        f"- Bootstrap replicates: `{profile['bootstrap_replicates']}`",
        f"- RNG partitions: `{profile['rng_partitions']}`",
        f"- RNG preflight and monitoring: `{report.get('rng_evidence', [])}`",
        (
            "- Candidate contribution size by method: "
            f"`{profile['candidate_contribution_size_by_method']}`"
        ),
        f"- Frozen-candidate cap: `{profile['frozen_candidate_cap']}`",
        f"- Final H2H plan: `{profile['final_h2h']}`",
        f"- Execution scope: `{report['execution_scope']}`",
        f"- Roots: `{report['roots']}`",
        f"- Player-count support: `{support['player_counts']}`",
        f"- Declared k weights: `{support['k_weights']}`",
        f"- Controls: `{family['controls']}`",
        f"- H2H role: `{h2h['role']}`",
        (
            "- Tournament safety-limit games: "
            f"`{report.get('safety_limits', {}).get('games_safety_limit', 'unavailable')}` of "
            f"`{report.get('safety_limits', {}).get('games_attempted', 'unavailable')}` "
            "attempted games."
        ),
        (
            "- H2H completion: "
            f"`{h2h.get('games_completed', 'unavailable')}` completed of "
            f"`{h2h.get('games_attempted', 'unavailable')}` attempts; "
            f"`{h2h.get('games_safety_limit', 'unavailable')}` safety-limit attempts and "
            f"`{h2h.get('replacement_attempt_count', 'unavailable')}` replacements."
        ),
        *(
            _tournament_benchmark_lines(report["safety_limits"]["by_root_k"])
            if "statistical_interpretation_version" in report
            else []
        ),
        "",
        "## Distinct evidence summaries",
        "",
        *[f"- {line}" for line in report["claim_language"]],
        "",
        "## Method agreement",
        "",
        f"- Win-rate/TrueSkill final contribution overlap: `{report['agreement']['final_contribution_overlap']}`",
        f"- Common-population rank agreement: `{report['agreement']['rank_agreement']}`",
        f"- Admission counts: `{report['agreement']['admission_counts']}`",
        f"- Selection-conditioned H2H agreement: `{report['agreement']['selection_conditioned_h2h']}`",
        *[f"- {note}" for note in report.get("trueskill_interpretation", {}).values()],
        "",
        "## H2H decisions",
        "",
        f"- Unresolved pairs: {h2h['unresolved_pair_count']}",
        f"- Cycle groups: {h2h['cycle_group_count']}",
        f"- Ordinary intervals and simultaneous practical bounds are retained in `{h2h['pair_intervals_artifact']}`.",
        "",
    ]
    lines.extend(f"- {note}" for note in h2h.get("method_notes", []))
    lines.extend(
        [
            "",
            "### Pairwise completed-game conclusions",
            "",
            "Effect and interval values below are percentage-point deviations from 50% balanced win probability.",
            "",
            "| Pair | Completed games | Effect | Simultaneous interval | Conclusion |",
            "| --- | ---: | ---: | --- | --- |",
        ]
    )
    for row in h2h.get("pair_intervals", []):
        low, high, effect = row["simultaneous_d_low"], row["simultaneous_d_high"], row["d_ab"]
        interval = (
            "unavailable" if low is None or high is None else f"[{100 * low:.4g}, {100 * high:.4g}]"
        )
        estimate = "unavailable" if effect is None else f"{100 * effect:.4g}"
        lines.append(
            f"| {row['strategy_a']} / {row['strategy_b']} | {row['games_completed']} | "
            f"{estimate} | {interval} | {row['decision_class']} |"
        )
    lines.extend(
        [
            "",
            "## Descriptive specialists and robustness",
            "",
            f"- Per-k specialists (absolute probability-point advantage over 1/k): `{report['robustness'].get('per_k_specialists', [])}`.",
            f"- Observed tournament score leaders: `{report.get('performance', {}).get('screening_score_leaders', [])}`.",
            f"- Pareto members: `{report['robustness']['pareto_members']}`.",
            f"- Maximin leader: `{report['robustness']['maximin_descriptive_leader']}`.",
            "These summaries describe the finite grid; they are not significance claims.",
        ]
    )
    from farkle.analysis.behavior_reporting import task7_markdown

    if "behavior_opportunity_parameters" in report:
        lines.extend(task7_markdown(report["behavior_opportunity_parameters"]))
    return "\n".join(lines)


def _write_text(path: Path, text: str, sidecar: ArtifactSidecar) -> None:
    def _writer(staged: Path) -> None:
        staged.write_text(text, encoding="utf-8")

    write_artifact_with_sidecar_atomic(
        path,
        sidecar,
        _writer,
    )


def _write_plot(
    path: Path,
    performance: pd.DataFrame,
    score_column: str,
    finalists: set[str],
    sidecar: ArtifactSidecar,
) -> None:
    import matplotlib.pyplot as plt

    selected = performance.sort_values("score_order_position").head(30)

    def write(staged: Path) -> None:
        fig, axis = plt.subplots(figsize=(10, 6))
        colors = [
            "#d95f02" if strategy in finalists else "#1b9e77" for strategy in selected["strategy"]
        ]
        axis.barh(selected["strategy"], selected[score_column], color=colors)
        axis.invert_yaxis()
        axis.axvline(0.0, color="black", linewidth=0.8)
        axis.set_xlabel("chance-adjusted tournament screening score")
        axis.set_ylabel("strategy configuration")
        axis.set_title("Descriptive tournament screening scores")
        fig.tight_layout()
        fig.savefig(
            staged,
            format="png",
            dpi=150,
            bbox_inches="tight",
            metadata={"Software": "farkle"},
        )
        plt.close(fig)

    write_artifact_with_sidecar_atomic(path, sidecar, write)


def run(
    cfg: AppConfig,
    *,
    force: bool = False,
    execution_scope: str = "root_pair",
    oracle_game_profile: Any | None = None,
) -> None:
    """Build JSON, Markdown, and plot outputs from compatible canonical artifacts."""

    from farkle.analysis.migration_audit import run as run_migration_audit

    roots = _roots(cfg)
    migration_path = run_migration_audit(cfg)
    migration, _ = _read_json(
        migration_path,
        operation="inventory_ignored_on_disk_artifacts",
    )
    family_manifest_path = cfg.h2h_candidate_family_manifest_path()
    power_plan_path = cfg.h2h_power_plan_path()
    family_membership_path = cfg.h2h_candidate_family_path()
    agreement_path = cfg.structure_agreement_summary_path()
    inference_path = cfg.h2h_pairwise_inference_path()
    h2h_counts_path = cfg.h2h_order_counts_path()
    dominance_path = cfg.h2h_dominance_summary_path()
    fronts_path = cfg.h2h_dominance_fronts_path()
    cycles_path = cfg.h2h_cycle_groups_path()
    root_h2h_path = cfg.h2h_root_agreement_path()
    trueskill_path = cfg.trueskill_candidate_contribution_path()
    performance_path = _performance_source(cfg, roots)
    family, family_sidecar = _read_json(family_manifest_path, operation="candidate_family_freeze")
    power_plan, _ = _read_json(power_plan_path, operation="score_test_power_plan")
    membership, _ = _read_frame(family_membership_path, operation="candidate_family_freeze")
    agreement, agreement_sidecar = _read_json(
        agreement_path, operation="selection_conditioned_method_agreement"
    )
    inference, _ = _read_frame(inference_path, operation="seat_adjusted_score_inference")
    validate_pair_conclusions(inference)
    expected_margin = cfg.head2head.delta_equivalence
    if not inference["practical_delta"].eq(cfg.head2head.practical_delta).all() or not (
        inference["delta_equivalence"].isna().all()
        if expected_margin is None
        else inference["delta_equivalence"].eq(expected_margin).all()
    ):
        raise ValueError("H2H report configuration differs from inference thresholds")
    h2h_counts, _ = _read_frame(h2h_counts_path, operation="concatenate_root_order_blocks")
    dominance, _ = _read_json(dominance_path, operation="summarize_dominance_claims")
    fronts, _ = _read_frame(fronts_path, operation="condensation_dag_fronts")
    cycles, _ = _read_frame(cycles_path, operation="detect_strongly_connected_cycles")
    _root_h2h, root_h2h_sidecar = _read_frame(
        root_h2h_path, operation="fixed_root_h2h_agreement_diagnostic"
    )
    _trueskill, trueskill_sidecar = _read_frame(
        trueskill_path, operation="equal_root_k_percentile_mean"
    )
    performance, performance_sidecar, score_column = _performance_frame(performance_path, roots)
    expected_seed_scope = "both_roots_combined" if len(roots) == 2 else "single_root"
    if {
        family_sidecar.seed_scope,
        agreement_sidecar.seed_scope,
        root_h2h_sidecar.seed_scope,
    } != {expected_seed_scope}:
        raise ValueError("report inputs use incompatible root scopes")
    family_hash = str(family["family_hash"])
    inference_hashes = set(inference["family_hash"].astype(str))
    if inference_hashes != {family_hash}:
        raise ValueError("report H2H inference does not match the frozen family hash")
    if set(h2h_counts["family_hash"].astype(str)) != {family_hash}:
        raise ValueError("report H2H counts do not match the frozen family hash")
    if (
        str(agreement.get("family_hash")) != family_hash
        or str(dominance.get("family_hash")) != family_hash
    ):
        raise ValueError("report agreement or dominance does not match the frozen family hash")
    if tuple(int(root) for root in family["root_seeds"]) != roots:
        raise ValueError("report candidate roots do not match configured roots")
    if str(power_plan["family_hash"]) != family_hash:
        raise ValueError("report H2H power plan does not match the frozen family hash")
    player_counts = list(performance_sidecar.required_player_counts)
    vectors, per_k_sources, safety_cells = _by_k_vectors(cfg, roots, player_counts)
    sources = [
        family_manifest_path,
        power_plan_path,
        family_membership_path,
        agreement_path,
        inference_path,
        h2h_counts_path,
        dominance_path,
        fronts_path,
        cycles_path,
        root_h2h_path,
        trueskill_path,
        performance_path,
        migration_path,
        *per_k_sources,
    ]
    from farkle.analysis.behavior_reporting import task7_summary

    behavior_summary, behavior_sources = task7_summary(cfg, roots)
    sources.extend(behavior_sources)
    rng_evidence, rng_sources = _rng_evidence_summary(cfg, roots)
    sources.extend(rng_sources)
    from farkle.analysis.analysis_guide import (
        build_guide,
        guide_product_reusable,
        guide_sources,
        render_guide_markdown,
        validate_guide,
    )

    sources.extend(guide_sources(cfg, roots))
    tournament_stability: dict[str, Any]
    if len(roots) == 2:
        rank_path = cfg.root_rank_stability_path()
        inclusion_path = cfg.root_bootstrap_top_n_inclusion_path()
        rank, _ = _read_frame(rank_path, operation="rank_stability")
        inclusion, _ = _read_frame(
            inclusion_path, operation="root_specific_bootstrap_top_n_inclusion"
        )
        sources.extend([rank_path, inclusion_path])
        tournament_stability = _tournament_stability_summary(rank, inclusion)
    else:
        tournament_stability = {
            "available": False,
            "interpretation": "single_root_no_combined_root_stability_claim",
        }
    output_json = cfg.structure_report_json_path()
    sources = list(dict.fromkeys(sources))
    output_markdown = cfg.structure_report_markdown_path()
    output_plot = cfg.structure_report_plot_path()
    outputs = [
        output_json,
        output_markdown,
        output_plot,
        migration_path,
        cfg.analysis_guide_json_path(),
        cfg.analysis_guide_markdown_path(),
    ]
    done = stage_done_path(cfg.stage_dir("reporting"), "structure_reporting")
    if not force and stage_is_up_to_date(
        done,
        inputs=sources,
        outputs=outputs,
        cfg=cfg,
        stage="reporting",
        freshness_key=_structure_reporting_freshness_key(cfg),
        sidecar_artifacts=outputs,
    ):
        return
    screening_leaders, best_score = _screening_leaders(performance, score_column)
    decision_counts = inference["decision_class"].astype(str).value_counts().to_dict()
    unresolved_pair_count = int((inference["unresolved"] | inference["nonviable"]).sum())
    if inference["equivalent"].any() and cfg.head2head.delta_equivalence is None:
        raise ValueError("equivalent H2H decisions require an explicit equivalence margin")
    configured_only_2p = player_counts == [2]
    unique_dominator = dominance.get("unique_best")
    h2h_role = (
        "primary_two_player_finalist_inference"
        if configured_only_2p
        else "external_two_player_finalist_diagnostic"
    )
    pair_intervals = _records(
        inference,
        [
            "pair_id",
            "strategy_a",
            "strategy_b",
            "games_attempted",
            "games_completed",
            "games_safety_limit",
            "replacement_attempt_count",
            "completion_game_rate",
            "completion_status",
            "pair_inferentially_viable",
            "pair_operationally_viable",
            "pair_claim_eligible",
            "d_ab",
            "ordinary_d_low",
            "ordinary_d_high",
            "simultaneous_d_low",
            "simultaneous_d_high",
            "holm_adjusted_p",
            "decision_class",
            *CONCLUSION_FLAGS,
            "practical_delta",
            "delta_equivalence",
        ],
    )
    candidate_viability: dict[str, dict[str, Any]] = {}
    for raw in cast(list[dict[str, Any]], inference.to_dict(orient="records")):
        for prefix in ("strategy_a", "strategy_b"):
            strategy = str(raw[prefix])
            status = {
                "strategy": strategy,
                "games_attempted": int(raw[f"{prefix}_games_attempted"]),
                "games_completed": int(raw[f"{prefix}_games_completed"]),
                "games_safety_limit": int(raw[f"{prefix}_games_safety_limit"]),
                "replacement_attempt_count": int(raw[f"{prefix}_replacement_attempt_count"]),
                "completion_rate": raw[f"{prefix}_completion_rate"],
                "operationally_viable": bool(raw[f"{prefix}_operationally_viable"]),
                "inferentially_viable": bool(raw[f"{prefix}_inferentially_viable"]),
                "min_candidate_completion_rate": float(raw["min_candidate_completion_rate"]),
            }
            if strategy in candidate_viability and candidate_viability[strategy] != status:
                raise ValueError("report candidate viability varies between comparisons")
            candidate_viability[strategy] = status
    candidate_viability_rows = [
        candidate_viability[strategy] for strategy in sorted(candidate_viability)
    ]
    h2h_games_attempted = int(h2h_counts["games_attempted"].sum())
    h2h_games_completed = int(h2h_counts["games_completed"].sum())
    h2h_games_safety_limit = int(h2h_counts["games_safety_limit"].sum())
    h2h_replacements = int(h2h_counts["replacement_attempt_count"].sum())
    report: dict[str, Any] = {
        "report_contract_version": STRUCTURE_REPORT_CONTRACT_VERSION,
        "statistical_interpretation_version": _STATISTICAL_INTERPRETATION_VERSION,
        "trueskill_interpretation": _TRUESKILL_INTERPRETATION,
        "rng_evidence": rng_evidence,
        "behavior_opportunity_parameters": behavior_summary,
        "profile": resolved_profile_metadata(
            cfg,
            final_candidate_count=int(family["candidate_count"]),
            pair_count=int(power_plan["unordered_pair_count"]),
            planned_h2h_games=int(power_plan["total_completed_required"]),
            h2h_games_per_root_order_block=int(
                power_plan["n_completed_required_per_root_order_block"]
            ),
        ),
        "execution_scope": execution_scope,
        "roots": list(roots),
        "finite_grid_conditionality": True,
        "support": {
            "player_counts": player_counts,
            "k_aggregation_operation": performance_sidecar.operation,
            "k_weights": _normalized_weights(performance_sidecar, player_counts),
            "chance_baseline": "1/k",
            "missing_cell_policy": performance_sidecar.missing_cell_policy,
        },
        "conditioning": {
            "tournament_performance": performance_sidecar.conditioning,
            "trueskill": trueskill_sidecar.conditioning,
            "h2h": (
                "frozen finite-grid candidate family; formal inference conditions on "
                'termination_status == "completed"'
            ),
            "winner_conditioning": "unconditional_tournament_performance_not_winner_conditioned",
        },
        "candidate_family": {
            "family_hash": family["family_hash"],
            "candidate_count": family["candidate_count"],
            "controls": family["controls"],
            "mandatory_diagnostics": family["mandatory_diagnostics"],
            "initial_cutoffs": family["initial_cutoffs"],
            "final_cutoffs": family["final_cutoffs"],
            "admission_counts": family["admission_counts"],
            "projected_workload": family["projected_workload"],
        },
        "performance": {
            "screening_score_leaders": screening_leaders,
            "score_order_method": _RANK_METHOD,
            "leader_score": best_score,
            "interpretation": "descriptive_complete_support_tournament_screening",
            "primary_rate": "win_rate_per_attempt",
            "chance_delta": "win_rate_per_attempt - 1/k",
            "completed_only_rate": "win_rate_given_completion",
            "completed_only_rate_role": "diagnostic",
            "strategy_safety_limit_exposures": _records(
                performance,
                [
                    "strategy",
                    "raw_attempted_exposures",
                    "raw_completed_exposures",
                    "raw_safety_limit_exposures",
                    "safety_limit_exposure_rate",
                ],
            ),
        },
        "safety_limits": {
            "by_root_k": safety_cells,
            "games_attempted": sum(
                cell["games_attempted"]
                for cell in safety_cells
                if cell["estimate_scope"] == "combined_roots"
                or (len(roots) == 1 and cell["estimate_scope"].startswith("root_"))
            ),
            "games_completed": sum(
                cell["games_completed"]
                for cell in safety_cells
                if cell["estimate_scope"] == "combined_roots"
                or (len(roots) == 1 and cell["estimate_scope"].startswith("root_"))
            ),
            "games_safety_limit": sum(
                cell["games_safety_limit"]
                for cell in safety_cells
                if cell["estimate_scope"] == "combined_roots"
                or (len(roots) == 1 and cell["estimate_scope"].startswith("root_"))
            ),
        },
        "robustness": _robustness(vectors, player_counts),
        "agreement": agreement,
        "h2h": {
            "role": h2h_role,
            "family_hash": family["family_hash"],
            "candidate_count": int(power_plan["candidate_count"]),
            "unordered_pair_count": int(power_plan["unordered_pair_count"]),
            "planned_completed_games": int(power_plan["total_completed_required"]),
            "n_completed_required_per_root_order_block": int(
                power_plan["n_completed_required_per_root_order_block"]
            ),
            "decision_counts": {str(key): int(value) for key, value in decision_counts.items()},
            "unresolved_pair_count": unresolved_pair_count,
            "unresolved_nonviable_pair_count": int(inference["nonviable"].sum()),
            "equivalent_pair_count": int(inference["equivalent"].sum()),
            "statistical_advantage_pair_count": int(
                (inference["statistical_advantage_a"] | inference["statistical_advantage_b"]).sum()
            ),
            "statistical_advantage_and_equivalence_pair_count": int(
                (
                    inference["equivalent"]
                    & (inference["statistical_advantage_a"] | inference["statistical_advantage_b"])
                ).sum()
            ),
            "practical_dominance_pair_count": int(
                (inference["practical_dominance_a"] | inference["practical_dominance_b"]).sum()
            ),
            "delta_equivalence": cfg.head2head.delta_equivalence,
            "practical_delta": cfg.head2head.practical_delta,
            "superiority_family_alpha": float(power_plan["family_alpha"]),
            "superiority_error_control": "nominal_family_wise_holm",
            "simultaneous_bound_coverage": "nominal_family_wise_bonferroni",
            "planned_detection_power": float(power_plan["target_power"]),
            "planned_detection_target": "reject_zero_advantage_at_planning_alternative_given_completed_support",
            "planned_worst_scenario_power": float(power_plan["worst_scenario_achieved_power"]),
            "method_notes": _h2h_method_notes(cfg, power_plan),
            "games_attempted": h2h_games_attempted,
            "games_completed": h2h_games_completed,
            "games_safety_limit": h2h_games_safety_limit,
            "replacement_attempt_count": h2h_replacements,
            "completion_game_rate": (
                h2h_games_completed / h2h_games_attempted if h2h_games_attempted else None
            ),
            "safety_limit_game_rate": (
                h2h_games_safety_limit / h2h_games_attempted if h2h_games_attempted else None
            ),
            "by_pair_root_order": _records(
                h2h_counts,
                [
                    "pair_id",
                    "strategy_a",
                    "strategy_b",
                    "root_seed",
                    "order",
                    "n_completed_required",
                    "max_attempts",
                    "games_attempted",
                    "games_completed",
                    "games_safety_limit",
                    "replacement_attempt_count",
                    "wins_a",
                    "wins_b",
                    "completion_status",
                    "completion_game_rate",
                    "safety_limit_game_rate",
                ],
            ),
            "candidate_viability": candidate_viability_rows,
            "operationally_nonviable_candidates": sorted(
                row["strategy"]
                for row in candidate_viability_rows
                if not row["operationally_viable"]
            ),
            "cycle_group_count": int(dominance["practical_cycle_group_count"]),
            "cycles": _cycle_records(cycles),
            "fronts": _records(
                fronts,
                [
                    "strategy",
                    "practical_front",
                    "statistical_front",
                    "practical_cycle_group",
                    "statistical_cycle_group",
                    "round_robin_mean_win_rate",
                    "practical_net_wins",
                    "tournament_screening_score",
                ],
            ),
            "pair_intervals": pair_intervals,
            "pair_intervals_artifact": str(inference_path),
            "unique_best": unique_dominator,
            "unique_best_claim_permitted": bool(
                configured_only_2p and dominance["unique_best_claim_permitted"]
            ),
            "equivalence_enabled": cfg.head2head.delta_equivalence is not None,
            "root_specific_stability": agreement["root_specific_h2h_stability"],
        },
        "tournament_root_stability": tournament_stability,
        "migration": {
            "report": str(migration_path),
            "ignored_artifact_count": migration["ignored_artifact_count"],
            "artifacts_deleted": migration["artifacts_deleted"],
        },
        "artifact_sources": [str(path) for path in sources],
    }
    report["claim_language"] = _claim_lines(report)
    guide = build_guide(cfg, report, sources, oracle_game_profile=oracle_game_profile)
    validate_guide(guide)
    common: dict[str, Any] = {
        "producer": "structure_reporting",
        "scope": ArtifactScope.DIAGNOSTICS,
        "source_scope": ArtifactScope.H2H_2P,
        "weighted_quantity": "descriptive_and_inferential_evidence_summary",
        "k_aggregation_method": performance_sidecar.k_aggregation_method,
        "k_weights": performance_sidecar.k_weights,
        "support_count_role": "complete_configured_support_and_frozen_finalists",
        "uncertainty_method": "retain_source_intervals_and_decisions",
        "replication_unit": "source_specific",
        "conditioning": "finite_grid_with_selection_conditioned_h2h",
        "source_artifacts": sources,
        "grouping_keys": ["family_hash"],
        "player_counts": player_counts,
        "required_player_counts": player_counts,
        "missing_cell_policy": "fail",
        "seed_scope": family_sidecar.seed_scope,
    }
    json_sidecar = make_artifact_sidecar(
        cfg,
        output_json,
        operation="render_structure_report",
        consistency_columns=list(report),
        **common,
    )
    write_json_artifact_atomic(report, output_json, sidecar=json_sidecar)
    guide_json_sidecar = make_artifact_sidecar(
        cfg,
        cfg.analysis_guide_json_path(),
        operation="render_analysis_guide_v1",
        consistency_columns=list(guide),
        **common,
    )
    if force or not guide_product_reusable(
        cfg, cfg.analysis_guide_json_path(), guide, guide_json_sidecar
    ):
        write_json_artifact_atomic(
            guide, cfg.analysis_guide_json_path(), sidecar=guide_json_sidecar
        )
    guide_markdown_sidecar = make_artifact_sidecar(
        cfg,
        cfg.analysis_guide_markdown_path(),
        operation="render_analysis_guide_v1",
        consistency_columns=list(guide),
        source_artifacts=[cfg.analysis_guide_json_path()],
        **{key: value for key, value in common.items() if key != "source_artifacts"},
    )
    guide_markdown = render_guide_markdown(guide)
    if force or not guide_product_reusable(
        cfg, cfg.analysis_guide_markdown_path(), guide_markdown, guide_markdown_sidecar
    ):
        _write_text(cfg.analysis_guide_markdown_path(), guide_markdown, guide_markdown_sidecar)
    markdown = render_markdown(report)
    markdown_sidecar = make_artifact_sidecar(
        cfg,
        output_markdown,
        operation="render_structure_report",
        consistency_columns=["claim_language", "support", "agreement", "h2h"],
        **common,
    )
    _write_text(output_markdown, markdown, markdown_sidecar)
    plot_sidecar = make_artifact_sidecar(
        cfg,
        output_plot,
        operation="render_tournament_screening_score_plot",
        consistency_columns=["strategy", score_column],
        **common,
    )
    finalists = set(membership.loc[membership["final_family"].astype(bool), "strategy"].astype(str))
    _write_plot(output_plot, performance, score_column, finalists, plot_sidecar)
    write_stage_done(
        done,
        inputs=sources,
        outputs=outputs,
        cfg=cfg,
        stage="reporting",
        freshness_key=_structure_reporting_freshness_key(cfg),
        sidecar_artifacts=outputs,
    )


__all__ = ["render_markdown", "run"]
