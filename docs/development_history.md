# Development history and retained evidence

Consolidated October 11, 2026. This is historical engineering evidence, not a
task queue or production authorization. See the [documentation index](index.md),
[statistical methods](statistical_methods.md) and [operations](operations.md)
for current guidance.

## Two independent task sequences

The July-August 2026 **remediation** sequence repaired correctness, authentication
and execution, then evaluated capacity and physical layouts. The September 24
**first-release** sequence implemented outcome products, precision, RNG preflight,
independent H2H conclusions, behavior and the analysis guide. Its task numbers
reuse remediation numbers; they are not one backlog. Rejected remediation Task
7B storage work is unrelated to accepted first-release Task 7 behavior products.

Read original remediation narratives at Git revision
`7db67ccc94a143ebd16c335563513e89a84a62aa`; first-release narratives are available
in the pre-cleanup versions of `docs/implementation/`. The cleanup receipt below
records that revision. Use `git show REV:path` without restoring removed reports
to active context. Historical JSON hashes, paths and commands describe their
original experiments; disposable workspaces need not survive.

## Enduring decisions

- Full coordinate-owned PCG64DXSM streams replace scalar seed fingerprints.
  Worker count, scheduling and recovery do not own randomness.
- Safety-limit attempts have no winner/rank. Tournament primary performance
  counts all attempted player exposures; completed distributions, TrueSkill
  and H2H score tests keep their explicit completed-game conditioning.
- Artifact contract v3 binds scopes, schemas, source/method identity and
  completion. Old bytes cannot be promoted by replacing sidecars. Process-local
  authenticated snapshots never replace the fresh final root/root/pair audit.
- Roots and player counts run sequentially. Independent admitted stage units
  use bounded scheduling and exact durable-unit recovery. A fixed 1 GiB
  process-tree ceiling is not a scientific or artifact-validity invariant.
- Simulation owns publication; ingest coalesces adjacent batches; combine
  retains by-k bytes and an ordered concat manifest. Optional local scratch
  uses bounded cross-volume publication without moving canonical checkpoints.
- Two-root stability is fixed-design descriptive reproducibility. Screening
  and prediction do not establish a unique best strategy or causal effects.
- H2H plans are immutable; exact-plan cap approval/progress are separate.
  Statistical advantage, practical dominance and pairwise equivalence are
  independent conclusions. Equivalence is not transitive.

## Phase 6C-E qualification

**Qualified for Phase 7 after bounded recovery.** Qualification ran on
December 2–3, 2026, against clean producer revision `a4dc0cb6`. The final
implementation and test revision is `6b7eeb8d`. Its two changes from the
producer revision are oracle fixtures. Runtime code, configuration, and
protected protocols are identical across those revisions.

| Gate | Outcome and measured time |
| --- | --- |
| Repository preflight | Ruff, Black, Mypy, Pyright, RNG, and terminology checks passed. The ordinary suite and focused corrections account for 1,957 passes and two skips. The Windows account lacked file and directory symlink creation privileges. The junction test ran. |
| Independent science | 79 focused cases and three additional permanent oracles passed. Exhaustive scoring checked 923 face-count patterns corresponding to 55,986 ordered rolls. The supplemental checks cover 1,554 Holm families, all 729 oriented four-node graphs, and tournament and H2H high-word RNG coordinates. |
| Interrupted structure | Both cases passed in 3,601 seconds. The resumed result matches the uninterrupted baseline. Frozen noncompletion retains the candidate and withholds the affected claims. |
| Raw simulation and analysis | Raw simulation passed in 172 seconds. The analysis attempt took 2,530 seconds and stopped at an oracle replay assertion. In a 445-second continuation the corrected model replay, frozen family, real H2H agreement, and authenticated graph passed. All 16 existing raw Parquets retained their hashes and modification times. |
| Raw simulation to report | Passed after correcting the guide oracle for unavailable standardization. The first run and exact no-force replay took 3,331 seconds combined, within the 3,840-second oracle budget. Replay preserved 3,099 stable files byte-for-byte and 420 Parquet modification times. |
| Public Windows launcher | The initial cold attempt reached the test's 3,840-second watchdog during root 22 RNG preflight. The same fixture passed cap stop, exact-plan authorization, warm replay, and missing-Markdown recovery in a 2,432-second continuation. The launches took 802, 553, 517, and 519 seconds and returned 3, 0, 0, and 0. The uninterrupted cold runtime remains a capacity question. |

Combine now validates upstream producer science before recovery can quarantine
any prior dataset output. The two tracked combine fixtures now assert sealed
input and incompatible producer preservation, with selective recombination
still exercised by changing the bytes of a semantically valid source seal.
Other failures were resolved by correcting fixtures for sealed inputs, scoped
lifecycle reuse, bounded I/O retries, authenticated frozen H2H setup, and
unavailable batch precision. The Task 4B benchmark now calls the standalone
byte audit for its synthetic graphs. The raw-analysis oracle now replays models
through the same producer scope used to create them. The guide oracle reconciles
a nonzero observed discrepancy alongside absent precision and reference values.
The regression evidence covers scoped cross-revision reuse and incompatibility
rejection, read-only resume preview, interruption recovery, changed worker
counts, and resource admission and retries. Phase D's bounded Arrow allowance
and independently recounted H2H progress evidence carries forward.

The scientific verification also includes revised challenge precedence, the
5,160-strategy roster and incompatibility gates, hot-dice conservation and
historical availability, independent aggregation and exact ranks, likelihood
intervals and power, and report arithmetic. The independently inverted H2H
witness retains the balanced upper endpoint `0.0299972319`. Phase C's accepted
historical calculations and [marginal calibration](remediation/phase6c_c2_calibration.md)
were reused. Production retains sequential official-rank TrueSkill v3, with
original seat order breaking equal losing scores. Sigma describes model state
and held-out softmax is heuristic. Marginal interval eligibility is fixed by
the authenticated shuffle design. Joint diagnostics and two-root replication
are descriptive. H2H power is conditional on completed support, and its
family-wise level is nominal.

Fresh standalone byte audits passed for root 11, root 22, and the pair on
both completed fixtures. The raw-report audit checked 477, 477, and 48
artifacts and hashed 145,857,809 bytes in 35.73 seconds. The Windows audit
checked 1,895, 1,895, and 48 artifacts and hashed 241,491,763 bytes in
122.83 seconds. Each audit matched the invocation records and reported a
single qualifying producer revision and an unchanged artifact inventory.
Structural checks passed for all six scopes. The raw fixture uses relative
checkpoint references and its structural check required the producer's
working directory. The per-scope lifecycle, invocation and configuration
hashes are in the independent audit receipts.

The receipts record artifact contract v3, public config and derived/outcome
schemas v2, tournament method v3, RNG v2 using PCG64DXSM, ingest layout v4,
all-player batch v3, root stability v3, H2H schedule v2, corrected score
interval v2, H2H inference operation v4, structure report contract v11, and
analysis guide schema v1. They also record the resolved resource policies and
the method versions for each audited publication.

Windows used durable storage on `S:` and scratch on `C:`. It enforced a
12,288 MiB Job Object ceiling, with an 8,192 MiB scheduler budget and host
available-memory floor. The resolved layout used up to two workers, one
native and Arrow thread per process, one in-flight unit per worker, and
sequential roots and player counts. The highest observed Job commit was
532.5 MiB and the highest sampled process-tree RSS was 1,181.6 MiB.
The watchdog restart preserved 4,960 sealed raw files. Authorized resume
preserved 3,252 root Parquets, warm replay preserved 9,701 files, and report
repair preserved 3,288 Parquets. The final durable fixture occupied
164,553,387 bytes. Independent fixtures ran concurrently during part of
qualification, so these elapsed times reflect that host workload.

Qualification logs, JUnit results, reproduction scripts, and complete audit
and launcher receipts are retained locally under `data/phase6c-e-20261202/`.
The bounded fixture trees remain at their auditable paths under
`S:/f6ce-20261202/`. The original and recovered 106/107 trees matched their
preflight inventories of relative file names, sizes, and modification times.
The protected protocol files matched their Phase D bytes.

Phase 7 still needs representative cold and warm timings, physical I/O and
durable/scratch growth, process-tree RSS and Job commit headroom, numerical
build and authentication cost, and H2H progress cost under the intended
Windows topology. Use those measurements to size the workload before the
interruption/resume dress rehearsal and any later production launch.

## Phase 6C-D closeout

The cumulative review used `4738b8f1` as the Phase D starting point and
traced D1 through D4 at `804d70bd`, `ce575a3e`, `6be85071`, and
`5524d6ac`. D1 uses an early sidecar read to propose lineage. The publisher
verifies that lineage and the exact source bytes under the commit guards for
each publication. D2 shares a partition digest and validator result through
the guarded stamp write. Resume, manifest construction, and manifest readback
each authenticate afresh. D3 verifies each raw shard before applying its B3
producer bounds. Ingest layout and batch-index checkpoint identities bind the
changed boundaries. D4 derives telemetry from authenticated or newly sealed
terminal blocks. Independent final block authentication and the fresh
root/root/pair release audit retain their own authority.

The [bounded D5 integration](../tests/integration/test_phase_d_performance_pipeline.py)
passed in 134.97 seconds with one worker. It joined four authenticated raw
shard publications, one ingest partition, and six blocks from one frozen
H2H schedule. Each publication verified the measured roster, workload, or
schedule digest under a fresh guard covering the source and its seal. Ingest
used eight two-seat rows with the production B3 schema. Its logical output,
decoded bytes, retained backing, and temporary slice copies stayed within
their 384-byte allowances. The ordered ingested table exactly matched the
fixture input rows and schema.

An interruption after the ingest unit stamp preserved the partition,
seal, and stamp. Hash observations during stamping, resume, final
manifest construction, and final manifest readback used four distinct
guards. A second interruption preserved both H2H blocks of the first
terminal pair, including a terminal shortfall. Resume reran only the four
pending blocks. The frozen plan and schedule and the reused files kept
their digests and modification times. Every H2H progress payload matched a
full recount from independently authenticated blocks. The final counts
matched the deterministic synthetic block results in frozen order. The
fresh byte-deep release audit remains a Phase E qualification gate.

### Phase 7 performance handoff

| Work | Measured operation or byte counts | Bounded timing |
| --- | --- | --- |
| D1 shared inputs | Three shard writes and one H2H checkpoint reduced full data hashes from 21 to 7, read opens from 91 to 28, and application reads from 574,269 to 175,582 bytes. The byte total includes sidecars and schema reads. | The witness measured reads and operations. |
| D2 partition verification | One 256 KiB serial unit went from four full hashes and four validator calls to three each. Output reads fell from 2,097,152 to 1,572,864 bytes. One ingest partition went from 11 to 6 output hashes, from 16 to 7 footer reads, and from 377,001 to 181,519 output bytes read. | Paired medians were 0.131 to 0.132 s for the small serial unit, 0.502 to 0.491 s for an 8 MiB unit, and 8.89 to 9.28 s for ingest. |
| D3 Arrow bounds | The 4,096-byte witness emitted 3,004 logical bytes in both layouts. Decoded payload fell from 192,256 to 3,004 bytes, unique retained backing from 192,260 to 3,008 bytes, and observed Arrow pool peak from 196,224 to 9,536 bytes. A separate detached slice copied 256 bytes. | On 12,000 B3 rows at 12 seats, paired median ingest time was 0.340 to 0.357 s at a 32 MiB budget and 6.14 to 6.96 s at 256 KiB. |
| D4 H2H telemetry | At 4,096 pairs and 2,000 payloads, the pair census fell from 8,192,000 checks to zero. Each payload reads a scalar. The process retains one ID per observed terminal block to deduplicate updates. | Payload construction took 708.3 to 4.6 ms over the same 2,000 updates. This interval covers telemetry construction. |

At the default 32 MiB ingest setting, the B3 fixture peaked at 1.37 MB of
decoded backing and 5.45 MB of compaction copies. Its observed ingest Arrow
pool peak rose from 12.45 to 13.40 MB. The four 8 MiB buffer allowances cover
decoded input, pending backing, compaction, and writer input. Allocator
padding, codec scratch, NumPy work, and process-tree RSS need their own
capacity measurements. The fixture timings show mixed throughput effects.

The Phase 6A production projections used 68,800 shards and an upper envelope
of 11,175 pairs times 44,700 block updates. For one publication per shard,
the fixture rates imply 206,400 before and 68,800 after roster hashes in
publication. The old H2H census envelope was about 500 million pair checks.
Phase 7 still needs representative process-tree memory and commit headroom,
physical I/O and storage growth, end-to-end wall time, cold worker and
numerical-build verification cost, and warm authentication cost.

### Phase E carryover

Two [combine tests](../tests/unit/analysis/test_combine.py) failed in D2 and
also at the clean D1 baseline `804d70bd`.

- `test_changed_one_source_precisely_rewrites_one_partition` tries to
  overwrite a sealed curated input. Publication correctly rejects the change
  before the intended selective-partition check.
- `test_complete_repository_code_identity_change_invalidates_all_partitions`
  changes the producer identity while using the old curated artifacts.
  Publication correctly rejects the incompatible upstream scientific identity.

Phase E owns aligning those fixtures with authenticated producer and sealed
input behavior, then running the integrated qualification gates.

## Phase 6C-C closeout

The statistical review compared `2083b48a`, `bc017b6d`, `d14fb9e8`, and
`bd3575c5` against the Phase B closeout at `71c003d0`. The review traced
corrected score bounds through H2H decisions and dominance, marginal and
joint precision through performance products, exact order through finalist
admission and agreement, and the signed round-proxy gap through reporting.
Simulation, the strategy roster, frozen H2H scheduling, and the TrueSkill
method were unchanged. The earlier historical comparisons and
[rare-event calibration](remediation/phase6c_c2_calibration.md) were reused.

The [bounded witness](../tests/integration/test_phase_c_statistical_pipeline.py)
uses four strategies, one root, two seats, two batches, and eight hand-written
tournament rows. Five attempts completed. The report and guide publish 50%
for the declared `1/k` benchmark, 62.5% completion, and 31.25% completion
divided by `k`. Strategies 2 and 10 share first rank. The top-one win-rate
contribution selects 2. Strategy 11 has 0 wins in 4 attempts with a 95%
marginal upper bound of 0.6023646356. Its unoccupied seat has zero exposure
and no estimate. The batch interval is unavailable for its constant win
vector, and joint resampling retains a diagnostic label. The batch return
gap is −300 and −1.0 relative for the 600-point case, and the all-attempt
report aggregate is −243.75 and −1.0 relative.

The synthetic H2H plan authenticates three frozen finalists and six ordered
blocks of 154 completions each. Fixed counts produce two Holm superiority
decisions, two practical-dominance edges, and one equivalent pair. The
independent likelihood inversion gives balanced simultaneous bounds of
about [0.2300754365, 0.3533835324] for both dominant pairs and
[−0.0228080716, 0.0228080716] for the equivalent pair. The largest absolute
endpoint difference across the two confidence levels is below `5e-16` for
this witness. These bounds apply to the fixture's configured margins. The
witness checks v3 scientific identities and warm reuse of output bytes and
sidecars. It uses synthetic rating, HGB, and RNG reporting inputs where those
analyses are outside the closeout. It leaves full release qualification and
the separate TrueSkill pilot pending.

## Phase 6C-T closeout

The adoption decision after T4 retains the current production TrueSkill
method and closes the pilot without the T5 historical replay. The pilot
integrates over unobserved ordering within tied loser groups while
preserving official winners and order between score groups. Independent
posterior checks support its behavior on small tables. In the fixed 68/69
experiment the corrected Phase C admission policy selected strategy 7
over 47 at an equal TrueSkill cutoff score. Strategy 7 already qualified
through win rate, so the combined H2H family fell from ten to nine.
Held-out predictive changes were marginal. Interior ties made projected
production costs substantial and uncertain across the main and diagnostic
rating passes.

Retention is a computational and methodological trade-off. The reporting
limitation still applies. Official ordinal loser placements resolve equal
losing scores by original seat order, which can affect TrueSkill screening
and H2H candidate admission. The retained observations predate the revised
rules and strategy roster. [Phase 6C-T research archive](../pilots/README.md)

## Phase 6C-B closeout

Phase B began at Phase A revision `a08bc7a3`. The accepted increments were
`95dcc6e8` for cyclic final challenges and banking precedence, `17a35427`
for the strategy grid and roster identity, and `48fb97ab` for hot-dice
instrumentation. The cumulative review checked rule and schema changes along
the normal publication and recovery paths. It reused the independent scoring,
roster, compatibility, and scripted game evidence from B1 through B3.

### Bounded integration

The [Phase B witness](../tests/integration/test_phase_b_hot_dice_pipeline.py)
uses root 41, four seats, an eight-strategy grid with active dice thresholds
1 and 5, two batches, and eight shuffles. Each arm plays 16 games. Normal
limits apply except for one declared round-limited attempt. The witness
compares raw rows, ingest and curated rows, tournament checkpoint metrics,
all-player statistics, seat behavior, turn opportunity, and the behavior
section of the report. Synthetic parameter-response and HGB inputs supply
the unrelated report sections.

The one-worker arm completed normally. The two-worker arm exited after
writing the final checkpoint data and before publishing its seal. Restarting
with one worker recovered the previous authenticated aggregate and completed
without replaying a durable shuffle. Existing row and metric shards retained
their bytes and modification times.

Both arms published the same eight raw shard hashes and the same Parquet
bytes through seat behavior and turn opportunity. Each root's outcome and
behavior receipts authenticated in place. Since Phase A, the outcome
publication receipt has bound exact local seals and absolute paths. Different
root directories therefore have different receipt and derived provenance
hashes.

Across each arm's 64 player exposures, the independent raw reduction counted
274 opportunities, 241 actual continuations, and 146 automatic continuations.
The 15 completed games accounted for 271, 239, and 146 of those counts. The
one round-limited attempt accounted for 3, 2, and 0. Observation counts, sums
and squares reconciled with the all-player and winner-conditioned aggregates.
Per-turn and per-exposure numerators and denominators reconciled with the
published seat summaries and behavior report. The 15 completed games
triggered from seats 2, 3, and 4 and exercised cyclic wraparound.

A disposable control gave the legacy row shape a current test seal. Ingest
rejected the incompatible columns and preserved the fixture bytes. Historical
projection returned null for unavailable opportunities and actual continuations
and retained the recorded automatic count. The corresponding instrumented row
returned observed zeros. Earlier B2 and B3 checks cover rejection by historical
producer and checkpoint identity.

### Phase D and production capacity inputs

The B3 benchmark compared the B2 and B3 physical row schemas on the same
12-seat data. It wrote 6,144 rows from 384 distinct simulated games, using
Snappy, 430-row batches, and alternating the schema order across runs.
Throughput is the median of seven timed atomic Parquet writes from prebuilt
Arrow batches after a warm-up write for each schema. Decoded size is Arrow
buffer bytes.

| Metric | B2 | B3 | Change |
| --- | ---: | ---: | ---: |
| Compressed Parquet bytes | 1,343,365 | 1,494,080 | +11.2% |
| Decoded Arrow bytes | 3,303,776 | 4,188,512 | +26.8% |
| Writer rows per second | 22,184 | 21,091 | −4.9% |

The decoded increment is 144 bytes per 12-seat row, including the wider
roll counter. Use this increment in batch-memory estimates and retain the
compressed-size and writer measurements as fixture evidence. Production
compression, process-tree RSS, and end-to-end throughput still need
measurement under the production workload and resource policy.

### Phase C handoff

`test_reporting_writes_sidecar_validated_json_markdown_and_plot` fails in
the synthetic Task 8 fixture. While assembling H2H inputs, publication
encounters an incomplete frozen H2H plan and correctly refuses replacement.
B3 reproduced the same failure at the accepted B2 revision. Phase C owns
repairing the fixture's publication order or completeness. The bounded B4
witness exercises the affected behavior report through authenticated
simulation-derived inputs, independently of that fixture.

## Remediation experiments

Final JSON under `docs/remediation/` and tested benchmark drivers preserve
measurements, frozen gate parameters and conditional capacity models.

- Tasks 3A/3B and 4A-4D measured storage, RNG routing, H2H execution, graph
  authentication and recovery. The historical 6.3% storage-location effect
  missed its 10% scratch trigger. Local scratch was later added explicitly
  without changing statistical methods.
- Task 5A projected 10.47 days central and 19.73 days conservative before
  optimization. These were engineering projections, not observed production.
- Task 6 reduced exact route-local counts and compiled exact hashing/lag
  kernels. Bounded comparisons retained digests and measured 5.06x-9.06x
  speedups. A 64-partition alternative was 24.5% slower; production retained
  32. The August 27 rerun superseded earlier capacity coefficients.
- Task 7A separated fragmented historical seeds 54/55 from accepted seeds
  56/57. Its model was 127.30 hours central, 240.44 hours planning upper,
  `not_capacity_ready`. Both trees remain: tests read 54/55 and the density
  driver compares them with 56/57.
- Task 7B's width-16 H2H bundles preserved logical/downstream digests, but the
  primary publication improvement was 66.64% against a required 70%; simulation
  also missed its regression gate. The candidate was rolled back. Production
  remains per block. Final baseline/candidate repetitions and verdicts remain;
  failed development variants and quick/topology scratch are disposable.

## First-release acceptance

Frozen specifications remain under `docs/implementation/`. Recipes, protocol
lock and question map also have live runtime/test consumers. The capability
protocol is hash-locked; do not silently edit or relocate it.

| Work | Accepted behavior and retained evidence |
| --- | --- |
| Tasks 9, 1A/1B/2 | Bounded seat aggregation; exact completed score/rank/margin and stopped-score frequencies; authenticated coverage; explicit zero/undefined support; inverse-CDF summaries. Final memory evidence remains. |
| Task 3 | Five completed-outcome summaries with pointwise batch-percentile intervals/MCSE, shared root/k/replicate draws, exact resume and sparse/degenerate withholding. Game targets stay fixed. |
| Task 4 | Independent superiority/practical/equivalence flags, strict simultaneous equivalence bounds, mixed labels and nontransitive graphs. The numerical driver reproduces the retained power example without games. |
| Tasks 5A/5B/5C | Frozen correctness recipe, seeded capability assessment, required authenticated preflight/lightweight monitoring. Omitting exhaustive lags leaves PE/MC/MR required. Synthetic capability has declared batch/common-root blind spots. |
| Task 6 | Exact-plan interactive/noninteractive H2H approval, exit 3 on refusal, durable consent and exact resume with an unchanged configured cap. |
| Task 7 | Completed/safety/all-attempt seat behavior, once-per-game opportunity, observed and held-out matched parameter responses. No causal/state-specific interpretation. |
| Task 8 | Authenticated JSON and JSON-rendered Markdown guide: ten groups, 62 targets, distinct missing/verified-zero/unestimable/omitted statuses. |
| Task 10 | October 7 qualification: all 1,584 collected functional cases accepted across isolated runs, clean static gates and final audits. Windows normal-rule launch, strict Job Object, S: results/C: scratch, cap stop/approval, stable replay and report recovery. |

Task 10 repaired fragmented ingest footer admission through bounded coalescing
(physical layout 3, ingest cache 4), preserving ordered rows, schemas and methods.
The four inherited terminology findings were resolved. Older statements that
these products or repairs are pending are superseded.

Latest [capacity evidence](implementation/task10_capacity.json) projects
175.3 / 259.7 / 543.8 hours and 200.2 / 303.6 / 570.8 GiB durable storage for
lower / central / high-cost scenarios. These are engineering sensitivities,
not calibrated intervals or observed production. The
[validation record](implementation/task10_validation.json) retains commands,
snapshot identities, accepted followups and failed development results.
Qualified Windows artifacts and final measurements remain under `data/task10/`.

## Remaining limits

Qualification does not establish production capacity. Sparse conditional
precision may be withheld; monitors do not certify independence; equivalence
power differs from superiority detection power. Broad opponent-composition
experiments, fixed-matchup winner entropy, state-level causal explanations,
prescribed rankings and an automatic figure suite remain outside this release.
Recheck live disk capacity before execution; historical observations reserve
no space.

## October 11 cleanup receipt

The [game-count record](game_count.md) preserves historical/later subtotals,
the duplicate exclusion and development candidates before pruning.
Removed categories include repeated narratives, intermediate measurements,
generated notebook/profile exports, audit dumps, the obsolete analysis shim
and concurrent-root canary. Its replacement is the qualified Windows test.

Pre-cleanup Git revision: `0469cd8617c79add7c9d6d1005cbc2113da1c539`.
The working tree was clean before this cleanup; removed tracked narratives
remain available at that revision.

| Area | Before | After |
| --- | ---: | ---: |
| Documentation files | 106 | 69 |
| Active orientation lines | 1,247 | 302 |
| Files under `data/` | 1,156,951 | 1,144,048 |
| Logical data bytes | 151,672,874,140 | 151,490,080,653 |
| Notebook/research/export files | 136 | 8 |
| Logical notebook bytes | 45,581,047 | 1,620,143 |

The data and notebook trees shed 13,031 files and 226,754,391 logical bytes
(about 227 MB), in addition to root-level debris and consolidated documentation.
Logical sizes are not claims about physical disk reclamation on OneDrive/NTFS.
All seven research notebooks remain; their README explains the historical boundary.

Removed data units were the nested `data/data` benchmark scratch, the quick
Task 4A run, two pre-fix Task 4C runs, two smoke runs, four retired Step 5.5
canaries, the three Task 7B quick/candidate/topology diagnostics, the Task 8
`oracle-work`, `oracle-acceptance` and `oracle-final-work` development trees,
and `tmp_sim_fail`. Related pre-fix console/config files, failed-development
logs/snapshots and one-off evidence-collection helpers were also removed.
Each removed execution's available candidate win counts were recorded first.
Root audit/file listings, backups, orphan checkpoint/tool exports and three
untracked diagrams naming retired modules/scopes were removed as development
debris. Narrow ignore rules prevent those exports from returning.

Unique research results and partial authenticated work remain untouched.
Retention exceptions include seeds 54/55 and 56/57, all of `data/task10/`,
the Task 8 completion and final-acceptance evidence, final preflight/capability
evidence, preregistered benchmark plans and frozen specifications. Unverified
archives and other uncertain assets were retained.

Verification completed:

- All maintained Markdown links resolve; runtime-read recipes and the 62-row
  question map remain at their original paths. Both protocol-lock hashes match.
- All retained data trees have unchanged path/size/mtime signatures. All 400
  retained count aggregates also have unchanged SHA-256 hashes. No scientific
  artifact was rewritten, re-sidecarred or forcibly regenerated.
- 93 focused tests passed: terminology/RNG contracts, analysis-guide coverage,
  monitoring/capability arithmetic and maintenance/benchmark contracts,
  including historical capacity inputs. Two tests that execute actual games
  were deliberately excluded; no simulation was launched for this cleanup.
- Repository-wide Ruff and Black passed (259 Python files); Mypy passed all
  100 runtime modules; Pyright reported zero errors/warnings. Terminology,
  RNG and whitespace checks passed.
- The moved documentation auditor passed a scoped JSON-output smoke check.
  Its root discovery now accounts for `scripts/`, and pending deleted tracked
  files are excluded from discovery. CLI executable AST is unchanged apart
  from its module docstring's updated documentation link.

No statistical APIs, configurations, formulas or production settings changed.
