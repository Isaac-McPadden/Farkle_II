"""Compare pilot cells using the current admission policy and derive cost scenarios."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from replay import COUNTS, HERE, HISTORICAL, METHODS, REPO, ROOTS, read_json, save_json
from scipy.stats import kendalltau, spearmanr

from farkle.analysis.candidate_family import _contract_family, _rank_contribution, _top_set
from farkle.analysis.performance import _equal_weights, _exact_weighted_keys, _with_score_ranks
from farkle.utils.artifact_contract import sha256_file

RESULTS = HERE / "results"
COORDINATES = [(root, k) for root in ROOTS for k in COUNTS]


def ranked_contribution(frame, score, rank, ties=None):
    # Pilot estimates have their own JSON identity and no canonical production sidecar.
    return _rank_contribution(
        frame.assign(complete_support=True),
        label=score,
        score_column=score,
        declared_rank_column=rank,
        tied_rank_column=ties,
        sidecar=None,
    )


def rank_win_rate(frames):
    k_frames = (
        pd.concat(frames, names=["root", "k", "strategy"])
        .groupby(level=["k", "strategy"])[["wins", "attempts"]]
        .sum()
    )
    counts = [
        k_frames[column].unstack("strategy").loc[list(COUNTS)] for column in ("wins", "attempts")
    ]
    ids = counts[0].columns.to_numpy()
    wins, attempts = (count.to_numpy() for count in counts)
    scores = (wins / attempts - 1 / np.asarray(COUNTS)[:, None]).mean(axis=0)
    keys = _exact_weighted_keys(wins, attempts, _equal_weights(len(COUNTS)))
    frame = _with_score_ranks(pd.DataFrame({"strategy": ids, "score": scores}), ids, keys)
    return ranked_contribution(frame, "score", "score_order_position", "score_tied_rank")


def rank_trueskill(frames):
    percentiles = pd.concat(
        [
            frame["mu"].rank(method="average", pct=True).rename("percentile")
            for frame in frames.values()
        ],
        ignore_index=False,
    )
    scores = percentiles.groupby(level="strategy").mean().reset_index()
    scores = scores.sort_values(["percentile", "strategy"], ascending=[False, True])
    scores["rank"] = range(1, len(scores) + 1)
    return ranked_contribution(scores, "percentile", "rank")


def comparisons(left, right):
    shift = (right - left).abs()
    return {
        "spearman": float(spearmanr(left, right).statistic),
        "kendall": float(kendalltau(left, right).statistic),
        "max_abs_difference": float(shift.max()),
        "mean_abs_difference": float(shift.mean()),
    }


def compare_cells(strict, unordered, frames):
    summaries = {}
    for coordinate in COORDINATES:
        a, b = (cells[coordinate] for cells in (strict, unordered))
        x, y = (frames[mode][coordinate] for mode in METHODS)
        if not x.index.equals(y.index) or not x[["wins", "attempts", "completed"]].equals(
            y[["wins", "attempts", "completed"]]
        ):
            raise ValueError("Methods consumed different observations")
        if {shape: row["count"] for shape, row in a["shapes"].items()} != {
            shape: row["count"] for shape, row in b["shapes"].items()
        }:
            raise ValueError("Block support differs across methods")
        if coordinate[1] == 2 and not x.equals(y):
            raise ValueError("Two-player ratings should be identical")
        summaries[f"{coordinate[0]}/{coordinate[1]}"] = {
            "attempted": a["attempted"],
            "completed": a["completed"],
            "excluded": a["excluded"],
            "mean": comparisons(x["mu"], y["mu"]),
            "variance": comparisons(x["variance"], y["variance"]),
            "holdout_games": a["holdout_games"],
            "strict_holdout": a["holdout"],
            "unordered_holdout": b["holdout"],
            "strict_wall_seconds": a["wall_seconds"],
            "unordered_wall_seconds": b["wall_seconds"],
        }
    return summaries


def aggregate_shapes(cells):
    shapes = {}
    for (_, k), cell in cells.items():
        per_k = shapes.setdefault(k, {})
        for shape, row in cell["shapes"].items():
            agg = per_k.setdefault(shape, {"count": 0, "rating_seconds": 0.0})
            for field in agg:
                agg[field] += row[field]
    for per_k in shapes.values():
        for row in per_k.values():
            row["ms_per_update"] = 1000 * row["rating_seconds"] / row["count"]
    return shapes


def extrapolate(timings, ties):
    production = REPO / "data/results_seed_pair_106_107"
    counts = {}
    for root in (106, 107):
        analysis = production / f"results_seed_{root}/analysis/06_trueskill/by_k"
        counts[root] = {
            k: read_json(analysis / f"{k}p/ratings_{k}_seed{root}.done.json")["completed_games"]
            for k in ties
        }
    if sum(sum(count.values()) for count in counts.values()) != 77_812_440:
        raise ValueError("Production counts do not reconcile with supplied tie census")

    t3 = {
        (row["k"], row["pattern"]): row["ms"]
        for row in read_json(HERE.parent / "phase_6c_t/benchmark.json")
    }
    per_k = {}
    for k, rate in ties.items():
        distinct = ">".join(["1"] * k)
        n = sum(count[k] for count in counts.values())
        costs = {"completed": n, "tie_rate": rate}
        if k in timings["strict"]:
            strict_rows = timings["strict"][k]
            strict_ms = (
                1000
                * sum(r["rating_seconds"] for r in strict_rows.values())
                / sum(r["count"] for r in strict_rows.values())
            )
            unordered_rows = timings["unordered"][k]
            # Both arms execute the same kernel on the entire two-player stream.
            distinct_ms = strict_ms if rate == 0 else unordered_rows[distinct]["ms_per_update"]
            tied = [r for s, r in unordered_rows.items() if s != distinct]
            tied_ms = (
                1000 * sum(r["rating_seconds"] for r in tied) / sum(r["count"] for r in tied)
                if tied
                else 0
            )
            measured_ms = (1 - rate) * distinct_ms + rate * tied_ms
            hybrid = dict.fromkeys(
                ("bottom", "25_percent_interior", "all_eligible_interior"), measured_ms
            )
            costs.update({"distinct_ms": distinct_ms, "tied_ms_observed": tied_ms})
        else:
            strict_ms = t3[k, "strict"]
            bottom_ms = t3[k, "bottom"]
            triple_share = 0.174 if k == 12 else 0
            base_ms = (1 - rate) * strict_ms + (rate - triple_share) * bottom_ms
            if triple_share:
                base_ms += triple_share * t3[k, "triple bottom"]
            interior_increment = (rate - triple_share) * (
                t3.get((k, "interior"), bottom_ms) - bottom_ms
            )
            hybrid = {
                "bottom": base_ms,
                "25_percent_interior": base_ms + 0.25 * interior_increment,
                "all_eligible_interior": base_ms + interior_increment,
            }
        per_k[k] = {
            **costs,
            "strict_ms": strict_ms,
            "serial_one_pass_days": {
                label: n * ms / 86_400_000 for label, ms in {"strict": strict_ms, **hybrid}.items()
            },
        }
    one = {
        label: sum(row["serial_one_pass_days"][label] for row in per_k.values())
        for label in per_k[2]["serial_one_pass_days"]
    }
    return {
        "counts_by_root": counts,
        "per_k": per_k,
        "one_full_pass_days": one,
        "workflow_3p8_equivalent_pass_days": {label: 3.8 * days for label, days in one.items()},
        "hybrid_main_only_plus_strict_diagnostics_days": {
            label: days + 2.8 * one["strict"] for label, days in one.items()
        },
    }


def main():
    config = yaml.safe_load((HISTORICAL / "active_config.yaml").read_text())
    if config["k_aggregation"]["method"] != "equal-k":
        raise ValueError("Expected equal-k historical design")
    cells, frames = {}, {}
    for mode in METHODS:
        cells[mode] = {
            coord: read_json(RESULTS / f"{mode}_{coord[0]}_{coord[1]}.json")
            for coord in COORDINATES
        }
        if any(row["identity"]["method"] != METHODS[mode] for row in cells[mode].values()):
            raise ValueError("Unexpected cell method identity")
        frames[mode] = {
            coord: pd.DataFrame(cell["strategies"]).set_index("strategy")
            for coord, cell in cells[mode].items()
        }
    if not all(cell["exact_baseline"] for cell in cells["strict"].values()):
        raise ValueError("Strict reproduction incomplete")
    cell_comparison = compare_cells(cells["strict"], cells["unordered"], frames)
    win_rate = rank_win_rate(frames["strict"])
    frozen_path = HISTORICAL / "seed_pair_analysis/02_candidate_freeze/h2h_2p/candidate_family.json"
    frozen = read_json(frozen_path)
    pair = HISTORICAL / "seed_pair_analysis"
    historical_ts_path = pair / "01_trueskill/across_k/candidate_percentile_contribution.parquet"
    historical_win_path = (
        pair / "00_root_stability/cross_seed/performance_root_combination_across_k.parquet"
    )
    for name, path in (("trueskill", historical_ts_path), ("win_rate", historical_win_path)):
        if sha256_file(path) != frozen["source_identity"][name]["sha256"]:
            raise ValueError("Retained contribution differs from frozen source")
    historical_ts = pq.read_table(historical_ts_path).to_pandas().set_index("strategy")
    historical_win = (
        pq.read_table(historical_win_path)
        .to_pandas()
        .query("estimate_scope == 'combined_roots'")
        .sort_values(["across_k_score", "strategy"], ascending=[False, True])
        .set_index("strategy")
    )
    legacy_win_ranks = dict(
        zip(historical_win.index, range(1, len(historical_win) + 1), strict=True)
    )

    size = config["screening"]["candidate_contribution_size"]
    cap = config["head2head"]["candidate_cap"]
    protected = set(config["screening"]["controls"]) | set(
        config["screening"]["mandatory_diagnostics"]
    )
    comparison = {}
    for mode in METHODS:
        ts = rank_trueskill(frames[mode])
        family, initial, final, history, _ = _contract_family(
            win_rate=win_rate,
            trueskill=ts,
            contribution_size=size,
            candidate_cap=cap,
            protected=protected,
        )
        ts_top = _top_set(ts, final["trueskill"])
        win_top = _top_set(win_rate, final["win_rate"])
        rows = [
            {
                "strategy": s,
                "trueskill_rank": ts.ranks[s],
                "trueskill_shared_rank": ts.tied_ranks[s],
                "trueskill_percentile": ts.scores[s],
                "win_rate_rank": win_rate.ranks[s],
                "win_rate_shared_rank": win_rate.tied_ranks[s],
                "win_rate_score": win_rate.scores[s],
            }
            for s in ts.ordered
        ]
        comparison[mode] = {
            "family": sorted(family),
            "trueskill_top": sorted(ts_top),
            "win_rate_top": sorted(win_top),
            "initial_cutoffs": initial,
            "final_cutoffs": final,
            "contraction_history": history,
            "ranking": rows,
        }
        if mode == "strict":
            summary = comparison[mode]
            summary["retained_trueskill_rank_differences"] = sum(
                ts.ranks[s] != int(historical_ts.loc[s, "candidate_contribution_rank"])
                for s in ts.ranks
            )
            summary["retained_trueskill_max_percentile_error"] = max(
                abs(ts.scores[s] - historical_ts.loc[s, "mean_percentile_rank"]) for s in ts.ranks
            )
            summary["legacy_float_win_rate_rank_differences"] = sum(
                win_rate.ranks[s] != legacy_win_ranks[s] for s in win_rate.ranks
            )
            summary["legacy_win_rate_max_score_difference"] = max(
                abs(win_rate.scores[s] - historical_win.loc[s, "across_k_score"])
                for s in win_rate.ranks
            )
            summary["retained_family_equal"] = sorted(family) == frozen["candidates"]
    timings = {mode: aggregate_shapes(cells[mode]) for mode in METHODS}
    ties = dict(
        zip(
            (2, 3, 4, 5, 6, 8, 10, 12),
            (0, 0.034, 0.074, 0.125, 0.185, 0.319, 0.459, 0.589),
            strict=True,
        )
    )
    summary = {
        "methods": METHODS,
        "ranking_policy": "Phase C exact pooled-root attempt win rates with equal k weights. "
        "TrueSkill equally weights root/k mean-rating percentiles. Numeric strategy ID breaks score ties.",
        "policy_source": "f9d8c9ec",
        "comparison_code_sha256": sha256_file(__file__),
        "cell_artifact_sha256": {
            f"{mode}/{root}/{k}": sha256_file(RESULTS / f"{mode}_{root}_{k}.json")
            for mode in METHODS
            for root, k in COORDINATES
        },
        "cells": cell_comparison,
        "admission": comparison,
        "shape_timings": timings,
        "elapsed_seconds": {
            mode: sum(cell["wall_seconds"] for cell in cells[mode].values()) for mode in METHODS
        },
        "peak_working_set_mib": {
            mode: max(cell["peak_working_set_mib"] for cell in cells[mode].values())
            for mode in METHODS
        },
        "production_extrapolation": extrapolate(timings, ties),
    }
    save_json(RESULTS / "comparison.json", summary)


if __name__ == "__main__":
    main()
