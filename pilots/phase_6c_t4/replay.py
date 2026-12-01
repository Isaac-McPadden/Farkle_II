"""Replay retained 68/69 cells sequentially with independently published cell results."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import pyarrow.parquet as pq
import trueskill
import yaml

from farkle.analysis.trueskill_screening import (
    classify_trueskill_row,
    mu_softmax_heuristic_probabilities,
)
from farkle.utils.arrow_batches import iter_parquet_tables_by_bytes
from farkle.utils.artifact_contract import sha256_file
from farkle.utils.writer import atomic_path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HISTORICAL = REPO / "data/results_monitor_30_seed_pair_68_69"
CANDIDATE = HERE.parent / "phase_6c_t/candidate.py"
sys.path.insert(0, str(CANDIDATE.parent))
from candidate import BETA, TAU, score_groups, update  # noqa: E402

ROOTS = (68, 69)
COUNTS = (2, 4, 5)
METHODS = {
    "strict": "trueskill-0.4.5-zero-margin-ordinal",
    "unordered": "phase-6c-t4-effective-zero-margin-unordered-losers-v1",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, data):
    with atomic_path(str(path)) as staged:
        Path(staged).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def cell_inputs(root, k):
    analysis = HISTORICAL / f"results_monitor_30_seed_{root}/analysis"
    source = analysis / f"01_curate/by_k/{k}p/game_rows.parquet"
    ratings = analysis / f"06_trueskill/by_k/{k}p/ratings_{k}_seed{root}.parquet"
    receipt = read_json(ratings.with_suffix(".done.json"))
    actual = {
        key: sha256_file(path)
        for key, path in (("source_sha256", source), ("parquet_sha256", ratings))
    }
    if any(receipt[key] != value for key, value in actual.items()):
        raise ValueError(f"Retained cell hashes differ at {root}/{k}")
    return source, ratings, receipt, actual


def provenance(mode, hashes):
    return {
        "method": METHODS[mode],
        "source": hashes,
        "environment": {
            "trueskill": trueskill.__version__,
            "beta": BETA,
            "tau": TAU,
            "draw_probability": 0,
            "prior_mu": 25,
            "prior_sigma": 25 / 3,
        },
        "replay_sha256": sha256_file(Path(__file__)),
        "candidate_sha256": sha256_file(CANDIDATE) if mode == "unordered" else None,
        "retained_config_sha256": sha256_file(HISTORICAL / "active_config.yaml"),
    }


def run_cell(root, k, mode, output):
    source, published, receipt, hashes = cell_inputs(root, k)
    evidence = provenance(mode, hashes)
    path = output / f"{mode}_{root}_{k}.json"
    if path.exists():
        existing = read_json(path)
        if existing["identity"] == evidence:
            print(f"{mode} {root}/{k} reused", flush=True)
            return
        raise ValueError(f"Incompatible pilot artifact: {path}")
    if mode == "unordered":
        baseline = read_json(output / f"strict_{root}_{k}.json")
        if baseline["identity"] != provenance("strict", hashes) or not baseline["exact_baseline"]:
            raise ValueError("Unordered replay requires an exact strict reproduction")

    process = psutil.Process()
    began = perf_counter()
    env = trueskill.TrueSkill(beta=BETA, tau=TAU, draw_probability=0)
    retained = {str(row["strategy"]): row for row in pq.read_table(published).to_pylist()}
    ratings = {player: env.create_rating() for player in retained}
    attempted, exposures, wins = Counter(), Counter(), Counter()
    shapes = {}
    total_rows = completed = 0
    ntrain = math.floor(receipt["completed_games"] * 0.8)
    frozen = None
    prediction = np.zeros(3)
    columns = ["outcome_schema_version", "termination_status", "winner_seat"]
    columns.extend(
        f"P{s}_{field}" for s in range(1, k + 1) for field in ("strategy", "rank", "score")
    )

    for _, _, batch in iter_parquet_tables_by_bytes(
        source,
        columns=columns,
        max_batch_bytes=16 * 2**20,
        max_batch_rows=4096,
        use_threads=False,
    ):
        for row in batch.to_pylist():
            game = classify_trueskill_row(row, k)
            players = game.players
            if len(set(players)) != k or any(p not in retained for p in players):
                raise ValueError("Unexpected strategy roster or repeated strategy")
            total_rows += 1
            attempted.update(players)
            if game.ranks is None:
                continue
            completed += 1
            exposures.update(players)
            winner = game.ranks.index(0)
            wins[players[winner]] += 1
            scores = [row[f"P{s}_score"] for s in range(1, k + 1)]
            groups = score_groups(scores, winner)
            if sorted(range(k), key=game.ranks.__getitem__) != [
                seat for block in groups for seat in block
            ]:
                raise ValueError("Retained rank order disagrees with score and seat order")
            shape = ">".join(str(len(block)) for block in groups)
            sample = shapes.setdefault(shape, {"count": 0, "rating_seconds": 0.0})
            if completed > ntrain:
                if frozen is None:
                    frozen = {p: (r.mu, r.sigma) for p, r in ratings.items()}
                probabilities = mu_softmax_heuristic_probabilities(
                    [frozen[p] for p in players], beta=BETA
                )
                target = np.eye(k)[winner]
                prediction += (
                    -math.log(max(probabilities[winner], 1e-15)),
                    np.sum((probabilities - target) ** 2),
                    int(np.argmax(probabilities) == winner),
                )

            start = perf_counter()
            if mode == "unordered" and len(groups) < k:
                prior = [ratings[p] for p in players]
                _, means, variances = update(
                    [r.mu for r in prior], [r.sigma for r in prior], groups
                )
                updated = [
                    env.create_rating(float(m), math.sqrt(v))
                    for m, v in zip(means, variances, strict=True)
                ]
            else:
                updated = [
                    team[0] for team in env.rate([[ratings[p]] for p in players], ranks=game.ranks)
                ]
            ratings.update(zip(players, updated, strict=True))
            sample["rating_seconds"] += perf_counter() - start
            sample["count"] += 1

    if (total_rows, completed, total_rows - completed, completed) != tuple(
        receipt[key]
        for key in (
            "attempted_games",
            "completed_games",
            "excluded_safety_limit_games",
            "performed_update_games",
        )
    ):
        raise ValueError("Replay cell support differs from retained receipt")
    rows = []
    for p, r in sorted(ratings.items(), key=lambda item: int(item[0])):
        ref = retained[p]
        if (attempted[p], exposures[p]) != (
            ref["strategy_attempted_exposures"],
            ref["strategy_completed_exposures"],
        ):
            raise ValueError("Replay strategy support differs from retained rating")
        if exposures[p] <= 0:
            raise ValueError("Expected evidence-backed ratings in every cell")
        rows.append(
            {
                "strategy": int(p),
                "mu": r.mu,
                "sigma": r.sigma,
                "variance": r.sigma**2,
                "wins": wins[p],
                "attempts": attempted[p],
                "completed": exposures[p],
            }
        )
    error = {
        key: max(abs(row[key] - retained[str(row["strategy"])][key]) for row in rows)
        for key in ("mu", "sigma")
    }
    if mode == "strict" and any(error.values()):
        raise ValueError(f"Strict baseline differs from published at {root}/{k}: {error}")
    ntest = completed - ntrain
    result = {
        "identity": evidence,
        "root": root,
        "k": k,
        "attempted": total_rows,
        "completed": completed,
        "excluded": total_rows - completed,
        "exact_baseline": mode == "strict",
        "published_max_abs_difference": error,
        "strategies": rows,
        "shapes": shapes,
        "holdout": dict(
            zip(("log_loss", "brier", "accuracy"), (prediction / ntest).tolist(), strict=True)
        ),
        "train_games": ntrain,
        "holdout_games": ntest,
        "wall_seconds": perf_counter() - began,
        "peak_working_set_mib": process.memory_info().peak_wset / 2**20,
    }
    save_json(path, result)
    print(f"{mode} {root}/{k}: {completed} updates in {result['wall_seconds']:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=METHODS)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(HERE):
        raise ValueError("T4 results must stay in the isolated pilot directory")
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((HISTORICAL / "active_config.yaml").read_text())
    if config["trueskill"] != {"beta": BETA, "tau": TAU, "draw_probability": 0}:
        raise ValueError("Pilot constants differ from retained config")
    for root in ROOTS:
        for k in COUNTS:
            run_cell(root, k, args.mode, output)


if __name__ == "__main__":
    main()

