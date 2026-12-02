# Canonical Data Artifacts

Every derived artifact has one logical scope, one precisely named operation,
and exactly one adjacent hash-bound sidecar. Current consumers reject an
artifact when its scope, method contract, content hash, freshness metadata, or
source identity is incompatible.

## Scopes

| Scope | Meaning |
| --- | --- |
| `by_k` | One concrete player count |
| `concat_ks` | Row-preserving concatenation across player counts |
| `across_k` | A declared cross-k estimator or summary |
| `cross_seed` | Two-root raw-count combination or stability diagnostic |
| `diagnostics` | Explicitly descriptive diagnostic output |
| `h2h_2p` | Two-player finalist simulation and inference |

Paths are resolved through `AppConfig`. A file from one scope cannot satisfy a
consumer for another scope.

Protocol values come from `farkle.protocols`. Public configuration schema 2
contains user controls only; run-context contract 4 authenticates the complete
implementation-contract metadata alongside the public configuration hash.
Removing version selectors does not remove version validation or permit old
sidecars to satisfy current stages.

## Sidecar contract

For data file `x.parquet`, metadata is written to
`x.parquet.sidecar.json`. Writers stage both files atomically, publish data,
publish the sidecar, and write completion state last. The sidecar binds:

- artifact, estimand, schema, and RNG versions;
- exact artifact SHA-256 and byte size;
- producer, source scope, output scope, and operation;
- a tagged `method_contract`;
- baseline, weighted quantity, support-count role, and conditioning;
- k support, declared weights, missing-cell policy, and root scope;
- uncertainty method and replication unit;
- source artifacts, manifest hashes, config hash, and code revision.

Artifact publication, sidecar validation, hashing, and canonical artifact reads
use bounded retries for transient filesystem failures. Retry classification is
based on portable exception and error semantics rather than operating-system or
sync-provider names, so local disks, network filesystems, and synchronized
storage follow the same contract. Persistent errors still fail closed.

When `io.temp_dir` is configured, growing files and temporary analysis
workspaces live under that absolute scratch directory instead of the results
tree. Publication remains per file: data is closed and published first, its
sidecar second, and completion state last. A same-filesystem publication uses
an atomic rename. A cross-filesystem publication streams through a bounded
destination-local staging file and atomically replaces the canonical path only
after the copy closes successfully. Existing destinations survive writer
failures, owned scratch files are cleaned on ordinary success/failure, and
crash-orphaned scratch files are ignored rather than broadly deleting a shared
scratch directory. Durable checkpoints keep their canonical names and cadence.

For a replaceable v3 publication, the writer verifies the staged pair and its
declared inputs before withdrawing the old sidecar. It keeps the prior pair
under `_execution` until the new sidecar commits. An installation error restores
the prior pair. If the writer process exits between installations, readers see
a missing sidecar and the next publication attempt restores the prior pair
under the writer lock. An interrupted first publication has no prior generation.
Its unsealed data cannot establish completion.

Simulation restart checks the checkpoint and both summary files under the cell
lock before deciding on completion, forced cleanup or resume. It authenticates
the withdrawn generation against the current cell and its exact roster and
workload sources. If different bytes occupy the canonical path, the interrupted
writer's staged sidecar must identify them before rollback. Execution then
authenticates the restored pair. Resume preview reports pending verification.
Standalone tournament calls with pending rollback evidence require restart
through the owning run configuration.

Streamed ingest rows, row-preserving curated files, rare-event shards and
counter checkpoints, and auxiliary per-k TrueSkill exports receive the same
adjacent hash-bound sidecars as final summaries. A no-force resume may publish
a genuinely missing sidecar for bytes already covered by a valid completion
stamp; it validates rather than replaces any sidecar that already exists.
Completed single-entry all-player and seat batch manifests are deterministic
artifacts: the data/sidecar pair publishes first, then the manifest/sidecar pair,
then completion. Shared live simulation manifests keep their append-only phase
and are authenticated only when their producer finalizes the ordered root.

Method tags are `operation`, `h2h`, `trueskill`, `diagnostic_band`,
`conditional_metrics`, `turn_metrics`, and `root_combination`. The method
procedure must exactly equal the sidecar operation identifier.

## Lifecycle and freshness

The only lifecycle states are:

- `not_started`
- `partial_resumable`
- `complete_valid`
- `complete_stale`
- `blocked_by_cap`

Freshness includes every statistical contract version, RNG version, chance
baseline, k support and weighting, conditioning, multiplicity, and candidate
family identity. Old completion stamps cannot validate replacement outputs.

## Simulation and row artifacts

Simulation outputs are rooted at `cfg.results_root`. The runner owns immutable
`(root, k, shuffle_index)` coordinates. Outcome-schema-v2 rows carry root, k,
shuffle index, game index, deterministic batch ID, RNG provenance, exact
`n_turns`, and an explicit `termination_status`. A `safety_limit` row is an
attempted game with no winner, winning score, victory margin, or player ranks;
all nullable winner/rank fields remain null rather than crediting P1.

Tournament checkpoints and resumable metric chunks use tournament-method-v3.
They conserve `attempted_games = completed_games + safety_limit_games` and
`total_wins = completed_games`, with attempted, completed, and safety-limit
exposure counters by strategy. Both version identifiers participate explicitly
in freshness identity, so winner-only predecessor artifacts cannot resume into
this contract.

Tournament method v3 adds the per-seat fields `hot_dice_opportunities`,
`actual_hot_dice_continuations`, and `automatic_hot_dice_continuations`.
Current raw rows record non-null signed 32-bit counts, including round-limited
attempts. The roll count is also signed 32-bit. At the largest representable
round count, 32,767 rounds plus one challenge at 1,000 rolls per turn fit
within that width. The outcome classification remains v2.

Historical `P<seat>_hot_dice` stores the automatic count.
`project_seat_hot_dice` reads it and returns null for opportunities and actual
continuations. A zero in a current row represents a measured count. Historical
artifacts retain their original schema and scientific identity and can resume
under their original tournament method.

Winner-conditioned tournament summaries and all-player batch metrics expose
all three counts. Seat behavior v2 summarizes them per actual turn and per
exposure under the existing termination strata. See the
[counting rules](rules.md#hot-dice-counters).

Artifact-contract-v3 simulation publication is producer-owned. Each row shard,
metric chunk, checkpoint, summary, strategy manifest, and workload plan is
written to its configured staging location and authenticated there before
canonical publication. The adjacent sidecar is then published; a crash may
leave data without a sidecar, but such bytes are pending work and can never be
consumed, completed, or sidecarred in place. Resume recomputes that coordinate.

Forced simulation cleanup checks the requested cells before deleting any file.
An exactly matching, unsealed workload plan from a prior cap stop can be
removed before retry. Sealed outputs use checked resume. Unrecognized occupants
of reserved output paths require a new output root. Shared output directories
and neighboring files remain in place. Authenticated shard output directories
must be inside the run root and reachable without links or junctions.

The append-time row and metric records carry the producer-captured content
hash, byte length, sidecar hash, and Arrow-schema fingerprint. Finalization
sorts these records by semantic coordinate, removes execution-only timestamp
and process fields, and publishes one immutable native manifest. Completion
lists that manifest root instead of expanding every shard into the completion
inventory. Routine completion and resume validate exact sidecar/manifest
bytes, declared data lengths, canonical paths, code/config identity, and every
manifest membership record without rereading or schema-opening every data
shard. Same-length in-place corruption is outside this metadata-fast path;
the explicit release audit remains byte-deep and rehashes every adjacent-v3
artifact, including simulation files outside analysis scope directories.

Ingest and curate operate by k and preserve those identifiers. Curate first
attempts an independent filesystem copy-on-write reflink of each byte-identical
ingest Parquet and falls back to a physical copy with a configured byte-bounded
buffer. Its authenticated manifest records the selected representation,
backend, fallback reason, source/output hashes, schema, and row count. Reflinks
are treated as mutable files: current source bytes, source sidecars, schema,
code identity, and stage identity must still validate.

Ingest resolves each configured root/k simulation lifecycle once in the parent.
That pass authenticates the immutable native manifest and completion, rejects
noncanonical/missing/duplicated/reordered shard membership, and freezes ordered
shard coordinates, paths, declared byte lengths, content hashes, sidecar hashes,
and schema fingerprints into a pickle-safe snapshot. Workers receive only their
assigned snapshot and stream bounded Arrow batches; unit sidecar publication,
validation, final partition validation, and completion never rediscover the
simulation tree. Routine ingest completion binds the authoritative manifest and
completion roots rather than enumerating every concrete shard as an ad hoc input.
The lifecycle pass and snapshot parse remain separate checks, but neither is
multiplied by writer, publisher, validator, or finalization layers.

Ingest physical layout 4 reserves one quarter of `resources.stage_batch_bytes.ingest`
for each of the decoded Arrow input, unique pending backing buffers, compaction
destination, and writer input. The logical output is independently limited to
the same byte allowance. Workers authenticate each raw shard under file protection
before applying B3 producer bounds to its strings and rank lists. Changed byte,
batch-row, or row-group controls bind a different ingest identity.

Projection of other variable-width Parquet inputs uses a conservative one-row
envelope or a budgeted dictionary sizing projection. Small slices that pin large
buffers are copied within a separate allowance. The Arrow buffer measurements
exclude allocator padding, Parquet scratch and non-Arrow work. Worker admission
and process-tree memory controls cover the broader worker footprint. Ordered
rows, values and nullable/list types are preserved, and coalescing prevents one
output row group per shuffle.

Combine normalizes one canonical physical Parquet partition per k. The logical
`concat_ks` table is the deterministic k-ordered, row-ordered scan of those
partitions; no canonical monolithic Parquet is stored. The shared partitioned
stage lifecycle gives every k an exact source identity, atomic output and
sidecar, authenticated unit stamp, row count, target-schema identity, and
output hash. The final `concat_ks` manifest publishes only after all configured
partitions validate and carries complete repository code identity. A changed
source resumes only its k, while a changed code identity invalidates every
partition. `analyze combine --deep-verify` rereads all logical rows and hashes;
`--materialize PATH` creates an explicitly non-canonical compatibility Parquet
inside `combine/concat_ks` for release packaging.

Combine likewise authenticates each curated by-k source once in the parent and
captures its exact artifact, sidecar, schema, byte-length, and row-count identity.
Partition writers use the captured schema projection and bounded scanner without
an extra `pq.read_schema` discovery call. Validators compare output provenance
to the captured source identity instead of reopening or rehashing the upstream
source. Arrow/Parquet allocator failures containing recognized resource signals
remain classified resource failures and are not reported as authenticated-source
corruption. Shared partition execution caps process workers at the number of
pending independent units, including after resume and resource retry.

## All-player metrics and performance

`cfg.metrics_all_player_batch_path(k)` contains one row per
`(root, k, batch, strategy)`. It includes every attempted player-game exposure,
including all safety-limit participants as losses, zero-point turns, and
maximum-round abort exposure counts. It publishes attempted, completed,
safety-limit, win, and loss counts plus safety-limit exposure rates. Exact
estimators include:

- turn-weighted return: total final score / total turns;
- game-weighted exact return: mean of final score / turns;
- rounds-proxy return and its absolute/relative gap;
- turn/round mismatch prevalence.

Winner-only outputs use `win_conditioned_*` fields and cannot satisfy the
unconditional schema.

Per-k performance uses `win_rate_per_attempt = wins / attempted exposures` as
the primary rate. Its chance delta remains `win_rate_per_attempt - 1/k`, so a
safety-limit attempt intentionally penalizes every participant. Wilson checks
and batch MCSE use that same per-attempt denominator. The completed-only
`win_rate_given_completion` is a labeled diagnostic and is accompanied by its
completed exposure count. Across-k canonical performance is the
complete-support equal-k mean of the per-attempt chance delta; raw attempted,
completed, safety-limit, win, and loss counts remain reconstructible. Joint
batch-vector resampling supplies rank, top-N, contrast, and shortlist
diagnostics.

Separate outputs report Pareto membership, maximin descriptive leadership,
controls, finite chance-relative log odds, pairwise k contrasts, per-k spread,
and cross-k Spearman/Kendall agreement. Boundary logits are unavailable.

## Seat, game, RNG, and roll diagnostics

Seat counts are canonical at `(root, batch, strategy, k, seat)` and separately
record attempted, completed, and safety-limit exposures. Strategy and
population effects use the per-attempt win indicator within k relative to
`1/k`; a safety-limit attempt gives no seat a win. Cross-k standardization
requires identical common support and declared weights. Exposure-weighted
cross-k mixtures are separate diagnostics. Self-play reports a primary
per-attempt P1 rate and a labeled completed-only diagnostic. Paired mirrored
effects are winner-conditioned products and therefore exclude safety-limit
attempts while reporting their excluded counts.

Game-length and multi-target game summaries use attempted games; their
strategy-conditioned counterparts use one seated-strategy exposure per seat
per attempted game. Winner/margin/close-game products use completed games or
completed seated-strategy exposures only. Every game-stat output states its
observational unit and its completed/safety-limit support. Canonical seat
strategy columns match `P<seat>_strategy`; `winner_strategy` is never treated
as another exposure. RNG lag diagnostics use two non-redundant semantics.
Strategy groups contain seat exposures keyed by `(strategy_id, k)`, ordered by
`(root_seed, k, shuffle_index, game_index, seat_index)`, and report win and
round-count correlations. Matchup groups contain one game per sorted
participant-ID multiset and `k`, ordered by
`(root_seed, k, shuffle_index, game_index)`, and report round-count correlations
only. Matchups are not expanded once per participant. Exact stable partitions
own eligibility, bounded local ordering, authenticated unit stamps, and the
validated completion manifest. The
`zero_centered_descriptive_reference_band_*` fields are approximate descriptive
references based on lagged-pair count; they do not establish or refute
independence. Roll diagnostics exactly enumerate all ordered outcomes for one
through six dice.

## TrueSkill and HGB

TrueSkill ratings are canonical only per root and k. The candidate contribution
normalizes percentile rank within each complete root/k cell and averages those
percentiles. Tau-zero and reversed-order results are diagnostics. Held-out
descriptive scores use `mu_softmax_heuristic` probabilities computed as
`softmax(mu / beta)`. TrueSkill sigma is ignored; these are heuristic
probabilities, not TrueSkill predictive probabilities. They do not affect the
canonical percentile candidate contribution.

HGB scoring and permutation importance are evaluated on held-out strategy
configurations and report fold variability and finite-grid support. Results are
associations. Full-grid fits may write future-only proposal rows without adding
them to the current strategy manifest.

## Two-root stability

Two-root performance first combines raw wins and exposures within each k, then
computes cross-k estimates. Root-specific estimates remain alongside the
combined result. Stability outputs include raw and standardized discrepancies,
threshold fractions, joint discrepancy diagnostics, rank correlations,
95th-percentile rank movement, root bootstrap top-N inclusion, controls,
shortlist changes, matched-count convergence, and first/second-half drift.

Roots are deterministic simulation domains for one fixed design. These outputs
label intervals as Monte Carlo precision intervals and practical categories as
positions relative to declared thresholds. Joint-bootstrap outputs are
descriptive reference quantiles and exceedance frequencies. They contain no
significance or rejection classification and do not support root-population or
multiple-testing inference.

## H2H family, schedule, and inference

The family is the union of the top 75 canonical win-rate entries, top 75
TrueSkill entries, configured controls, and mandatory diagnostics. A cap
contracts both unprotected tails simultaneously. Family tables and manifests
record every rank, admission reason, cutoff round, removal, overlap, content
hash, and projected workload.

The power plan binds the family, effects, alpha, target power, seat scenarios,
exact first-crossing allocation, RNG version, and score procedure in a schedule
hash. Its power is explicitly conditional on achieving the planned completed
games in every pair/root/order cell. Immutable pair/root/order blocks carry that
hash and coordinate-owned RNG identity. The power plan and block manifest
remain byte-immutable after publication. The execution stage owns a separate
`execution_state.json` containing cap authorization, the family and schedule
hashes, lifecycle state, completed block count, and total block count. Raising
only the operational total-game authorization changes this state without
rewriting either statistical-design artifact. Inference requires execution to
be `complete_valid` and to match every manifest cell; a cell that exhausts its
attempt cap is unresolved and does not claim achieved power.
If final completion-stamp publication is interrupted, a no-force resume
authenticates the frozen block set and canonical execution outputs, then writes
only the missing stamp; it does not replay blocks or rebuild the aggregate.
An invalid or missing block sidecar instead makes only that immutable coordinate
pending for deterministic replay; existing unauthenticated data bytes are never
re-sidecarred.

Pair outputs are grouped by their owning stages under
`results_seed_pair_X_Y/seed_pair_analysis`: root stability, TrueSkill,
candidate freeze, H2H power, H2H execution, H2H inference, H2H digest,
agreement, and reporting. Canonical scope directories remain beneath those
stages.

Inference reports root-combined and labeled root-specific `q_AB`, `q_BA`, and
`d_AB = 0.5(q_AB - q_BA)`, score-inversion intervals, Holm decisions,
Bonferroni simultaneous practical bounds, and root agreement diagnostics.
Equivalence is unavailable unless a margin is explicitly configured.

Practical and statistical graphs retain unresolved comparisons. Strongly
connected cycle groups record members, strongest and weakest internal edges,
and a deterministic representative shortest cycle. Fronts are zero-indegree
layers of the condensation graph. A unique-best claim requires direct
practical dominance over every finalist.

## Agreement, reports, and migration

Canonical Markdown, JSON, and plot outputs require sidecar-validated inputs.
Reports state roots, k support, weights, controls, conditioning, candidate
provenance, intervals, unresolved evidence, cycles, and the decision rule for
each meaning of “best.” Outside two-player analyses, H2H is labeled as an
external finalist diagnostic. Report-contract-v4 also states the primary
per-attempt tournament rate and publishes attempted/completed/safety-limit
games by root and k plus strategy exposure counts and rates.

The migration report inventories ignored old on-disk artifacts and identifies
their canonical replacements. It never deletes user results, and current code
never reads those files.
