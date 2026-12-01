# Phase 6C-T research archive

**Closed after T4. Retain production's strict-order TrueSkill method and
skip the full 106/107 replay in T5.**

The pilot treats within-group order among equal-scoring losers as
unobserved, preserving official winners and comparisons between different
score groups. Independent numerical integration supported the pilot's
posterior means and variances on small tables. In the 68/69 replay, the
strict arm reproduced every published rating mean and standard deviation.
The unordered arm changed the top-eight admission decision and reduced the
combined candidate family from ten to nine. Held-out log loss improved by
about 0.001 per game at four and five players, with nearly unchanged Brier
scores and mixed accuracy changes.

The unordered replay took 109.5 seconds against 74.6 seconds for strict
updates. Across 3.8 equivalent production rating passes, the bottom-tie
scenario estimates 5.95 serial days and assigning a quarter of eligible
proxies interior-pair cost yields 17.59 days. The corresponding strict
estimate is 2.73 days. Larger interior blocks can cost more. The
full production tie-position mix and cost of the diagnostic passes remain
uncertain. Retaining the strict method accepts its sensitivity to seat
order in exchange for lower computational cost and continuity with the
existing screening and diagnostic method.

The production reporting limitation still applies. Original seat order
resolves equal losing scores in the official ordinal placements TrueSkill
consumes. That convention can affect which strategies enter the H2H
candidate family through TrueSkill. The observed cutoff change applies to
the retained 68/69 experiment, whose rules and strategy roster predate
Phase B. [Production interpretation](../docs/statistical_methods.md#trueskill-and-hgb)

## Retained evidence

- The predeclared tolerances, independent posterior oracle and verification
  cases accompany the mathematical derivation and the synthetic feasibility
  measurements. [Protocol](phase_6c_t/protocol.md) · [T1–T3 report](phase_6c_t/report.md) · [Verification](phase_6c_t/verify.py) · [Measured benchmark](phase_6c_t/benchmark.json)
- The T4 comparison records the six cells per method, held-out scores,
  block-shape counts and timings, admission ranks, and production scenarios.
  Each cell JSON preserves the complete 80-strategy rating vectors and
  support, method identity, and input hashes. The compact JSON archive
  contains no game rows or production artifacts. [T4 report](phase_6c_t4/report.md) · [Comparison evidence](phase_6c_t4/results/comparison.json)

The research code lives outside the production package, preflight test
inventory, and release orchestration. It reuses current row classification,
exact win-rate ordering, candidate contraction and atomic writing helpers
from the Phase C baseline `f9d8c9ec`. The pilot has its own scientific method
ID and uses the repository environment. The measured Windows host used
Python 3.12.10, TrueSkill 0.4.5, NumPy 2.3.5, SciPy 1.15.3, pandas 2.3.3,
PyArrow 20.0.0, psutil 7.0.0 and PyYAML 6.0.3. Git preserves the original
bytes of the sources and cell files referenced by the evidence hashes.

## Reproduction

Run from the repository root in PowerShell with the root `.venv`. The
independent numerical tests use synthetic inputs and need no retained data.
The benchmark measures Windows peak working set and places its output in
ignored scratch.

```powershell
.\.venv\Scripts\python pilots/phase_6c_t/verify.py
.\.venv\Scripts\python pilots/phase_6c_t/benchmark.py
```

To rebuild the T4 comparison from the archived cells, copy them into scratch
and direct the comparison there. This reads the retained 68/69 contribution
files and 106/107 completion receipts. It performs no rating updates.

```powershell
$pilot = 'pilots/phase_6c_t4'
$scratch = "$pilot/scratch"
New-Item -ItemType Directory -Force $scratch | Out-Null
Copy-Item "$pilot/results/*.json" $scratch
.\.venv\Scripts\python -c "import sys; from pathlib import Path; sys.path.insert(0, 'pilots/phase_6c_t4'); import compare; compare.RESULTS = Path('pilots/phase_6c_t4/scratch'); compare.main()"
```

For a fresh T4 reproduction, use an empty ignored scratch
directory in place of the copy step. Run the strict arm first, then the
unordered arm, then the comparison command above. The source is the retained
`data/results_monitor_30_seed_pair_68_69` tree in its original location.
The replay verifies the source and rating hashes from the completion receipts
and requires exact strict reproduction before evaluating the unordered arm.

```powershell
.\.venv\Scripts\python pilots/phase_6c_t4/replay.py strict --output pilots/phase_6c_t4/scratch
.\.venv\Scripts\python pilots/phase_6c_t4/replay.py unordered --output pilots/phase_6c_t4/scratch
```
