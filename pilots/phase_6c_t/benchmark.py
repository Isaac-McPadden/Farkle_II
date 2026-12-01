"""Fresh process per kernel and fixture. Run directly to emit the bounded T3 table."""

import json
import os
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import psutil
from candidate import grid_resolution, update
from verify import ENV


def fixture(k, pattern):
    i = np.arange(k)
    m = 25 + (i * 7 % 11) - 5
    s = 4 + (i * 3 % 5)
    if pattern == "bottom":
        sizes = [1] * (k - 2) + [2]
    elif pattern == "interior":
        sizes = [1, 2] + [1] * (k - 3)
    elif pattern == "two blocks":
        sizes = [1, 5, 6]
    elif pattern == "triple bottom":
        sizes = [1] * (k - 3) + [3]
    elif pattern == "large bottom":
        sizes = [1, k - 1]
    else:
        sizes = [1] * k
    return m, s, np.split(i, np.cumsum(sizes)[:-1])


def worker(k, pattern):
    m, s, g = fixture(k, pattern)
    teams = [(ENV.create_rating(float(a), float(b)),) for a, b in zip(m, s, strict=False)]
    ranks = list(range(k))

    def run():
        return ENV.rate(teams, ranks=ranks) if pattern == "strict" else update(m, s, g)

    proc = psutil.Process()
    before = proc.memory_info().rss
    result = run()
    samples = []
    count = 12 if pattern in ("strict", "bottom", "large bottom") else 2
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(count):
            run()
        samples.append((time.perf_counter() - t) * 1000 / count)
    peak = proc.memory_info().peak_wset
    tracemalloc.start()
    run()
    traced = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    diff = None
    if k == 12 and pattern != "strict":
        finer = update(m, s, g, 2 * grid_resolution(g))
        diff = [float(np.max(abs(x - y))) for x, y in zip(result, finer, strict=False)]
    return {
        "k": k,
        "pattern": pattern,
        "ms": statistics.median(samples),
        "ms_batches": samples,
        "baseline_MiB": before / 2**20,
        "peak_MiB": peak / 2**20,
        "traced_MiB": traced / 2**20,
        "refinement": diff,
    }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(worker(int(sys.argv[1]), sys.argv[2])))
    else:
        rows = []
        for k in (2, 3, 4, 5, 6, 8, 10, 12):
            patterns = (
                ["strict"] + (["bottom"] if k >= 3 else []) + (["interior"] if k >= 4 else [])
            )
            if k == 12:
                patterns.extend(["triple bottom", "large bottom", "two blocks"])
            for p in patterns:
                cmd = [sys.executable, __file__, str(k), p]
                row = json.loads(subprocess.check_output(cmd, text=True))
                rows.append(row)
                print(k, p, round(row["ms"], 3), row["refinement"], flush=True)
        print(platform.platform(), platform.processor())
        path = Path(__file__).with_name("scratch") / "benchmark.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(rows, indent=2) + "\n")
        os.replace(temp, path)
        assert all(
            all(x <= t for x, t in zip(r["refinement"], (1e-4, 1e-3, 1e-2), strict=False))
            for r in rows
            if r["refinement"]
        )
