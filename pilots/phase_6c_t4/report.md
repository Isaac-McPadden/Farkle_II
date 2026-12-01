# Phase 6C-T4 | Retained 68/69 TrueSkill replay

## Design and baseline

Each arm started from the default Gaussian skill prior with mean 25 and SD 25/3.
Both used beta 4.166667, tau 0.1 and the zero-margin decisive likelihood. The
strict arm ran TrueSkill 0.4.5. The unordered arm used the verified T1–T3
quadrature on equal-scoring loser groups and the same production update
whenever the complete order was observed. The recorded winner stayed first.
The two-player cells give a control because there can only be one loser.

The replay streamed the six curated Parquets in retained physical row order,
with the production row classifier and its completed-game rule. The byte
hashes of curated rows and published ratings matched the historical rating
receipts before replay. Each arm covered 136,800 attempts and 136,139 completed
updates. The 661 safety-limit exclusions still contributed attempts to
win-rate denominators. All means and SDs for all 80 strategies in each of the
six strict cells reproduced exactly. Strict reproduction completed before the
unordered arm began. The independent unordered method ID and input/code
hashes are recorded per cell. [Replay implementation](replay.py)

For TrueSkill admission, average the shared within-cell percentiles of mu
equally over the six root/k cells and order by descending contribution with
ascending numeric strategy IDs for equal contributions. For win rate, pool
wins and attempted exposures over both roots within k, then use the corrected
Phase C exact equal-k order. The centered score subtracts the common 1/k
reference within each k. Selection uses numeric strategy IDs to resolve exact
ties and descriptive agreement can use shared ranks. The configured top
eight per method, candidate cap of twelve, and empty protected sets applied
to both arms through the same balanced-tail contraction function.
[Comparison implementation](compare.py)

## Ratings and candidate admission

| Root / players | Completed | Mu Spearman | Mu Kendall | Mean / max absolute mu shift | Mean / max absolute variance shift |
|---|---:|---:|---:|---:|---:|
| 68 / 2 | 35,673 | 1.00000 | 1.00000 | 0 / 0 | 0 / 0 |
| 68 / 4 | 17,999 | 0.99906 | 0.98418 | 0.435 / 5.130 | 0.426 / 4.533 |
| 68 / 5 | 14,400 | 0.99782 | 0.97342 | 0.624 / 6.561 | 0.404 / 4.283 |
| 69 / 2 | 35,670 | 1.00000 | 1.00000 | 0 / 0 | 0 / 0 |
| 69 / 4 | 17,997 | 0.99876 | 0.98354 | 0.503 / 5.339 | 0.415 / 4.562 |
| 69 / 5 | 14,400 | 0.99801 | 0.97595 | 0.549 / 6.202 | 0.426 / 4.670 |

Means use rating points and variances use points squared. Variance rank
Spearman correlation ranged from 0.99116 to 0.99426 at four players and
0.99086 to 0.99283 at five. The five-player cells had the lower mean-rank
correlations and the largest mean shifts. The aggregate TrueSkill contribution
had Spearman 0.99896 and Kendall 0.98668. All final ratings were finite with
positive variances. The per-cell JSON files contain the full rating vectors
and support counts. [Comparisons and per-strategy admission ranks](results/comparison.json)

All 80 recomputed strict TrueSkill contribution scores and positions match
the published contribution exactly. The corrected Phase C win-rate policy
changes four positions relative to sorting the legacy displayed float scores,
with no movement across the top-eight win-rate boundary. The strict combined
family matches the historical frozen family. Neither arm activates the cap.

| Strategy | Phase C win-rate position | Strict TS position / percentile | Unordered TS position / percentile |
|---|---:|---:|---:|
| 17 | 6 | 6 / 0.854167 | 6 / 0.856250 |
| 31 | 5 | 7 / 0.825000 | 7 / 0.829167 |
| 47 | 18 | 8 / 0.825000 | 9 / 0.820833 |
| 7 | 7 | 9 / 0.820833 | 8 / 0.820833 |
| 3 | 8 | 10 / 0.808333 | 10 / 0.806250 |
| 78 | 24 | 11 / 0.804167 | 11 / 0.806250 |

The strict tie at positions 7 and 8 is between 31 and 47, whose six
within-cell ranks both sum to 396. Under the unordered method, 7 and 47
both sum to 394 out of a possible 480. They share a contribution rank of 8.
Numeric ID determines the eighth selection. Strategy 7 already qualifies
through win rate, so the combined family loses 47 and admits no new member.

| Membership | Strict | Unordered |
|---|---|---|
| Win-rate contribution | 3, 7, 15, 17, 31, 37, 55, 75 | 3, 7, 15, 17, 31, 37, 55, 75 |
| TrueSkill contribution | 11, 15, 17, 31, 37, 47, 55, 75 | 7, 11, 15, 17, 31, 37, 55, 75 |
| Combined family | 3, 7, 11, 15, 17, 31, 37, 47, 55, 75 | 3, 7, 11, 15, 17, 31, 37, 55, 75 |
| Shared / win rate only / TrueSkill only | 6 / 2 / 2 | 7 / 1 / 1 |

This recovers the same family sensitivity as the earlier seat-reversal
experiment using a likelihood that discards the within-group order. On each
tied game the hybrid changes both the event and the inference algorithm.
T4 measures their joint effect under sequential filtering. It supplies
no evidence about whether strategy 47 would qualify in the revised production
experiment.

## Held-out winner prediction

Freeze ratings after the first floor(0.8 times completed games) in each
cell. Score each remaining completed winner from the frozen ratings using
production's softmax(mu / beta) heuristic. The full rating state continues
updating independently of the frozen prediction state, so this needs no
additional rating pass. The comparison uses the same outcomes and probability
mapping, and the heuristic uses means only.

| Players | Held out | Log loss strict / unordered | Brier strict / unordered | Accuracy strict / unordered |
|---|---:|---:|---:|---:|
| 2 | 14,269 | 0.502786 / 0.502786 | 0.350971 / 0.350971 | 69.70% / 69.70% |
| 4 | 7,200 | 1.178460 / 1.177345 | 0.669613 / 0.669476 | 37.50% / 37.53% |
| 5 | 5,760 | 1.397042 / 1.396033 | 0.735808 / 0.735833 | 30.61% / 30.35% |

The unordered arm lowered log loss in each of the four multiplayer cells.
Changes were about 0.001 per game when pooled by player count. Brier scores
were nearly identical and top-choice accuracy varied in direction. These are
descriptive results for two retained roots. The changes provide little
evidence for a practical predictive gain or for Gaussian probability
calibration.

## Measured replay cost

The six sequential cell runs took **74.6 seconds strict** and **109.5 seconds
unordered**, or **184.1 seconds combined** and **1.47×** per arm. These sums
include reading and classifying rows, constructing groups, applying updates
and scoring held-out predictions. They exclude interpreter startup,
preflight hashing and JSON publication. The measured process peak working sets
were **243.0 MiB strict** and **253.4 MiB unordered**. Each arm used one process.
These peaks include imported libraries and row batches.

In the shape notation below, the first 1 is the official winner. Remaining
entries give loser group sizes in descending score order. Times average
only the update loop body, including rating retrieval and write-back, across
both roots.

| Players | Group sizes | Games | Share of completed | Strict ms/game | Unordered ms/game |
|---:|---|---:|---:|---:|---:|
| 2 | 1>1 | 71,343 | 100% | 0.176 | 0.163 |
| 4 | 1>1>1>1 | 33,679 | 93.56% | 0.715 | 0.698 |
| 4 | 1>1>2 | 1,922 | 5.34% | 0.654 | 2.095 |
| 4 | 1>2>1 | 283 | 0.79% | 0.710 | 28.286 |
| 4 | 1>3 | 112 | 0.31% | 0.687 | 1.520 |
| 5 | 1>1>1>1>1 | 25,493 | 88.52% | 0.974 | 0.932 |
| 5 | 1>1>1>2 | 2,370 | 8.23% | 0.967 | 3.062 |
| 5 | 1>1>3 | 188 | 0.65% | 0.974 | 2.431 |
| 5 | 1>1>2>1 | 369 | 1.28% | 0.965 | 28.493 |
| 5 | 1>2>1>1 | 349 | 1.21% | 0.959 | 31.163 |
| 5 | 1>4 | 7 | 0.02% | 0.893 | 1.659 |
| 5 | 1>2>2 | 22 | 0.08% | 0.939 | 52.405 |
| 5 | 1>3>1 | 2 | 0.01% | 0.954 | 30.111 |

There were 2,317 tied games at four players (6.44%) and 3,307 at five
(11.48%). A tie above the bottom group occurred in 12.2% and 22.4% of tied
games at those sizes, respectively. Those games consumed 22.4% and 41.8%
of the unordered update time at the corresponding table sizes. The
two-player timing difference reflects measurement variability since both
arms execute the same updates and produce identical ratings.

## Production cost extrapolation

The retained 106/107 rating completion receipts give the actual count by k.
They sum to the supplied 77,812,440 completed games. The projection uses T4
average update costs and observed conditional tie costs at k=2, 4, 5, with
the supplied production tie frequencies. The k=2 kernel shares one cost
in both projections. At k=3, 6, 8, 10, 12 the projection uses T3 synthetic
fixtures. At k=12 it assigns 17.4% of all games to the bottom-triple proxy
and varies the remaining tied-game mix. The 25% and all-interior scenarios
move eligible pair proxies at k=6, 8, 10 and 12 to interior-pair cost.
These assumptions do not establish the frequency or cost of larger interior
groups. The twelve-player five-plus-six fixture took 625 ms in T3, so even
rare mixed groups could matter. [T3 benchmark](../phase_6c_t/benchmark.json)

| Cost scenario | One serial rating pass | Hybrid main pass plus strict diagnostics | Same method in all passes |
|---|---:|---:|---:|
| Strict | 0.72 days | 2.73 days | 2.73 days |
| Hybrid, bottom proxies at unmeasured sizes | 1.56 days | 3.58 days | 5.95 days |
| Hybrid, 25% of eligible proxies interior | 4.63 days | 6.64 days | 17.59 days |
| Hybrid, all eligible proxies interior | 13.82 days | 15.84 days | 52.52 days |

These are serial update-kernel scenarios with the measured small-replay
costs and T3 fixtures as inputs. The current production workflow executes
one main forward pass, one tau-zero pass, one reverse-order pass and an
approximately 80% forward training pass for held-out diagnostics. The
all-pass column uses 3.8 equivalent passes at the same unit costs for each
method. It approximates the unmeasured changes in prior distributions and
tie costs under reversal, tau zero and training. The middle column prices
a hybrid primary pass with strictly ordinal diagnostics for comparison.
Diagnostics under that arrangement would describe the strict model and
could not substitute for the hybrid's own diagnostics. I/O, reverse spool,
holdout scoring and durable checkpoints add wall time. Online ratings
depend on prior games, and the repository runs roots and table sizes
sequentially. Worker count cannot divide the stream into independent rating
updates. The table gives scenarios beyond the measured scope, with no
assumption that the range bounds production runtime.

## Decision

**Retain the current production method.** The unordered update is a
defensible sensitivity analysis and shows that seat-priority handling
can change admission. On these fixed observations the change removed one
candidate through the exact cutoff tie rule. Held-out winner prediction
changed little, while interior ties make the cost of applying the hybrid
throughout production uncertain and potentially substantial. The retained
68/69 rules and strategy roster predate Phase B. T4 stops at the small replay
and its cost extrapolation.

See the [Phase 6C-T closeout](../README.md) for the accepted adoption decision
and instructions for reproducing the comparison in scratch.
