# Statistical methods

Current estimands, conditioning and claim boundaries. Paths below name modules
under `src/farkle/`; verify formulas and sidecars in source before accepting a
claim. The [testing map](codex_context/testing_and_review_map.md) identifies
hand-checkable oracles.

## Workload and RNG

- `simulation/workload_planner.py`: smallest workload satisfying maximum full
  Wilson width and configured equal contiguous batches. The production profile
  uses 100 batches with at least 30 shuffles each; integration profiles differ.
- `utils/random.py`: scheme-2 `SeedSequence` namespaces and explicit
  `PCG64DXSM`; tournament and H2H seat streams derive directly from full-width
  semantic coordinates, never scalar fingerprints, worker order, or draw history.
- `simulation/run_tournament.py`: immutable root/k/shuffle-index ownership,
  block-level recovery by semantic coordinate, and explicit
  attempted/completed/safety-limit counters.

## Returns and performance

- `analysis/all_player_metrics.py`: k/schema-aware byte-bounded Arrow projection
  with stable source-row/seat accumulation over all attempted player-game
  exposures. A safety-limit attempt counts as a loss for every participant; explicit
  completed/safety-limit support; exact turn- and game-denominated returns;
  rounds proxy, mismatch prevalence, and maximum-round abort exposures. The
  absolute round-proxy gap subtracts game-weighted points per round from
  game-weighted points per actual turn. The relative gap divides by the exact
  game-weighted return and is unavailable at zero. A
  zero-turn/zero-round safety attempt has zero game-weighted return and no
  turn-weighted return; completed games still require positive denominators.
- `analysis/performance.py`: compact memory-mapped root/k count matrices feed
  primary per-attempt win rates relative to `1/k`, a
  labeled completed-only diagnostic, pointwise marginal exact win-rate bounds
  when the shuffle design qualifies, batch spread diagnostics
  `s_batch/sqrt(B)`, complete-support equal-k performance, declared
  alternatives, controls, Pareto, maximin, and joint batch-vector resampling.
  Bootstrap RNG is owned by root/k/replicate coordinates; fixed replicate-ID
  ranges run in parallel, publish atomic result shards, resume by authenticated
  range, and reduce in global replicate order before final publication.
- Tournament reports show the declared `1/k` reference, the observed game
  completion rate, and completion rate divided by `k` for each root/k.
  Exactly one official win per completed game makes the last quantity the
  population mean attempted win rate. The separately labeled completed-game
  win rate divides wins by completed exposures. Observed tournament
  leadership describes the configured opponent mixture. Direct H2H
  conclusions apply within the frozen finalist family.
- Tournament score order compares exact count ratios over complete support.
  The weighted chance reference is common to all strategies in a comparison.
  Equal weights and equal exposures across every k permit integer total wins.
  Other designs compare coefficients from exact exposure and weight ratios
  or use arbitrary-precision fractions. Declared weights use the decimal
  values of the configured weights. Per-k, across-k and bootstrap ordering
  break exact ties by ascending numeric strategy ID.
  `score_order_position` drives display and fixed-size selection.
  `score_tied_rank` preserves shared score ranks for correlations and
  pairwise preferences. Report leader groups, Pareto membership and
  maximin use exact comparisons.
- Marginal bounds use the 95% equal-tailed Clopper–Pearson interval for a single
  fixed strategy/root/k with one attempted exposure per shuffle. An
  authenticated built-in roster, workload and row lineage must establish
  complete unit-multiplicity support and a fixed game profile. Coordinate-owned
  randomization gives identically distributed seats, opponents and game
  randomness across shuffles under the independent-stream model. Safety stops
  are observed losses. Summaries that combine roots, player counts, seats or strategies
  carry no marginal binomial bounds. Zero wins, absent exposure
  and unverified interval support are distinct. The worst-case Wilson width
  remains the workload planning criterion. See the
  [C2 protocol and results](remediation/phase6c_c2_calibration.md).
- Player-count diagnostics include finite chance-relative log odds, pairwise k
  contrasts, within-k spread, and cross-k Spearman/Kendall agreement. Boundary
  logits are unavailable.
- `analysis/screening.py`: descriptive evidence only. Screening does not imply
  equality, final tiers, or unique-best status, and consumes the canonical
  all-attempt performance conditioning.
- `analysis/outcome_precision.py`: first-release completed win/loss rates,
  completed deficit and conditional margins use pointwise batch percentile
  intervals. Purpose 402 shares each root/k/replicate draw across all strategies,
  seats and ratios. Safety attempts never enter these completed denominators;
  seat=0 sums actual-seat vectors first. Insufficient batches/replicates,
  undefined or degenerate resamples withhold intervals and MCSE. This assumes
  exchangeable independent batches; it supplies neither simultaneous coverage
  nor additional H2H decisions. Configured game/replicate targets stay fixed.

## Exact outcomes and support

`analysis/outcome_distributions.py` and `outcome_publication.py` publish exact
completed score, competition-rank, midrank, losing/winning-margin and stopped-score
frequencies, with authenticated batch/roster coverage, support and summaries.
Seat=0 sums actual seats; missing coverage is not zero. Quantiles use the first
value reaching `ceil(n*p/100)`, without interpolation. Stopped scores and
completed outcomes retain distinct conditioning.

## Seat, game, and RNG diagnostics

- `analysis/seat_analysis.py`: attempted/completed/safety-limit exposures and
  wins by root, batch, strategy, k, and seat; per-attempt within-k effects
  relative to `1/k`; common-support cross-k standardization; separate exposure
  mixture and self-play outputs; completed-only mirrored effects.
- `analysis/game_stats.py`: attempted-game lengths and multi-target events,
  completed-only winner/margin products, and explicit observational units.
  Strategy-conditioned counts use only canonical `P<seat>_strategy` columns.
- `analysis/rng_diagnostics.py`: method-v4 exact eligibility and lag association
  through stable authenticated external partitions. Strategy groups use seat
  exposures ordered by the RNG-v2 tournament-player coordinate and report win
  and rounds. Matchup groups use one game per sorted participant-ID multiset,
  ordered by the game coordinate, and report rounds only. Their compact digest
  controls partitioning and display, while the full sorted participant vector
  controls identity, membership, merge, and grouping. Fixed max-lag rings are
  allocated only after eligibility. Cap selection uses semantic priority;
  exhaustion is `blocked_by_cap`. Zero-centered descriptive references use
  lagged-pair support and make no independence conclusion.
- `analysis/rng_preflight.py` and `rng_monitor.py`: required authenticated
  correctness preflight, coverage and lightweight batch monitoring, even when
  exhaustive game-level lags are omitted. Unsupported evidence stays insufficient;
  warnings do not automatically increase games. The frozen
  [correctness recipe](implementation/task5a_recipe.json) and
  [capability protocol](implementation/task5b_protocol.md) define applicability.
- `analysis/batch_monitor.py`: descriptive lag-one and standardized half drift,
  exact batch inventory/count checks and explicit unsupported/degenerate results.
  Conservative effect thresholds have no calibrated family-wise guarantee;
  measured capability does not certify universal independence.
- `analysis/roll_enumeration.py`: exact enumeration of all `6**d` ordered
  outcomes for dice counts one through six.

## TrueSkill and HGB

- `analysis/run_trueskill.py`: sequential canonical ratings per root/k only.
  Completed games use official ordinal placements. Original seat order
  resolves equal losing scores.
- `analysis/trueskill_screening.py`: complete-cell percentile-rank candidate
  contribution plus tau-zero and order diagnostics. Held-out descriptive scores
  use `mu_softmax_heuristic = softmax(mu / beta)`, explicitly ignore sigma, and
  are not TrueSkill predictive probabilities.
- TrueSkill sigma is model state, not a sampling standard error and not a
  cross-k uncertainty input.
- `analysis/run_hgb.py`: held-out strategy-configuration predictions and
  permutation association importance with fold variability and finite-grid
  support. Full-grid fits may propose only future simulation rows.

## Behavior and parameter responses

`analysis/seat_behavior.py` separates completed, safety-limit and all-attempt
views, including ratio-of-sums and mean-of-game-ratios actual-turn returns.
The round proxy gap is exact minus proxy. Opportunity counts games once, uses
completed turns and fixed equal-k weights separately per root; a k with no
completed games makes the overall mean unavailable.
Hot-dice opportunities count scoring resets to six. Actual continuations
count a subsequent six-dice roll that starts in the same turn. Automatic
continuations count actual continuations through the automatic branch.
Historical `hot_dice` records the automatic count under historical rules.
Historical opportunity and actual-continuation counts are unavailable.

`analysis/parameter_responses.py` uses the all-attempt target and complete
matched backgrounds, at most 25 levels per feature and three frozen pairs.
Observed probability-scale nonadditivity and held-out corner means are separate;
there is no cross-fold predicted interaction. These are descriptive/predictive
finite-grid associations, not causal effects.

## Two-root stability

- `analysis/root_stability.py`: combine total wins and exposures within k, then
  compute cross-k estimates. Retain root estimates, raw/standardized
  discrepancies, joint diagnostics, rank correlations, 95th-percentile rank
  movement, bootstrap top-N inclusion by root, convergence, and half drift.
- Interpretation is fixed-design reproducibility across two RNG domains. No
  root-population interval, heterogeneity model, significance/rejection
  classification, or multiple-testing inference is permitted. Batch precision
  fields and cross-k variance sums are diagnostics with no nominal coverage.
  Across-k precision, standardized discrepancies, half-drift precision and
  joint-reference comparisons require available positive batch spread from
  their contributing cells. Practical threshold positions describe the
  observed estimate. Raw differences and eligibility counts remain available.

## H2H

- `analysis/candidate_family.py`: top 75 from canonical performance positions
  and the published TrueSkill contribution ranks, plus protected
  controls/diagnostics. Positions resolve ties at a fixed-size cutoff.
  Shared performance ranks stay available for agreement statistics.
  Simultaneous balanced-tail
  contraction; complete provenance and family hash.
- `analysis/h2h_schedule.py`: Bonferroni planning threshold, exhaustive exact
  first-crossing allocation for the implemented two-proportion score rejection
  rule over every locked seat scenario, and equal root/order completed support.
  Power is conditional on reaching completed support. Blocks bind family and
  schedule hashes to stable RNG coordinates; cap authorization/progress is
  mutable state outside the byte-immutable plan and manifest.
- H2H power targets rejection of zero advantage at the planning alternative
  given completed support. Practical dominance and equivalence have separate
  criteria. The Holm family-wise error level and the Bonferroni simultaneous
  confidence level are nominal under the score-test model.
- `analysis/h2h_inference.py`: `d_AB = 0.5(q_AB-q_BA)`, constrained-null score
  test, score-inversion intervals, Holm decisions, simultaneous practical
  bounds, independent optional equivalence, and labeled root diagnostics.
  Eligible pairs expose separate directional statistical/practical flags,
  equivalence, unresolved, and nonviability. Equivalence requires both strict
  simultaneous bounds inside the configured tolerance, including when Holm
  rejects. Mixed display labels append `_and_equivalent`. The production 0.03
  tolerance is a declared cost/resolution compromise, not universal negligibility.
  Interval method `independent_two_proportion_score_inversion_v2` maximizes
  the binomial likelihood over the feasible probabilities at each raw
  difference, including boundary maxima. It inverts the uncorrected score
  statistic at the ordinary and Bonferroni levels and halves the raw endpoints
  for the balanced effect. This interval version belongs to the inference
  publication. The frozen schedule continues to use the zero-difference
  score-test identity for power and Holm testing.
- `analysis/dominance.py`: separate practical/statistical graphs, SCC cycles,
  condensation fronts, noninferential within-front order, and direct practical
  dominance over all finalists for unique best. Equivalent statistical advantages
  retain their directed edge and equivalence flag. Pairwise equivalence never
  forms transitive all-equivalent groups.

## Reporting and agreement

- `analysis/structure_agreement.py`: method overlap, common-population rank
  agreement, admission counts, selection-conditioned H2H agreement, and root
  H2H stability.
- `analysis/structure_reporting.py`: sidecar-validated JSON/Markdown/plot
  reports. The reporting completion binds the migration inventory as an output
  and reports TrueSkill's completed-game/safety-limit conditioning explicitly.
  Claim language is constrained by support, unresolved comparisons, cycles,
  configured equivalence, and direct-dominance evidence.
  Reporting retains independent flags and actual completed-game intervals,
  configured tolerance wording, and separate superiority/equivalence error-control
  statements. Planning power concerns rejection of zero advantage at the planning
  effect; changing only equivalence cannot increase sample targets. The current
  exact 150-finalist numerical example is reproducible with
  `scripts/task4_h2h_example.py`; no games are simulated by that script.

## Analysis guide

`analysis/analysis_guide.py` and `guide_questions.py` map ten workbook groups
and 62 targets to actual values, statuses, denominators, precision and claims.
The JSON is authoritative; Markdown renders it. Validation capability,
production observations and intentional omission remain separate. The guide
adds neither statistical analysis nor RNG.

## Primary oracles

- `tests/unit/analysis/test_performance.py`
- `tests/unit/analysis/test_safety_limit_root_analysis.py`
- `tests/unit/analysis/test_root_stability.py`
- `tests/unit/analysis/test_h2h_schedule.py`
- `tests/unit/analysis/test_h2h_inference.py`
- `tests/unit/analysis/test_dominance.py`
- `tests/integration/test_structure_toy_oracle.py`
- `tests/integration/test_simulation_to_report_oracle.py`
