# Phase 6C-T | Unordered loser groups

**Decision. Proceed to the small 68/69 rating-only sensitivity replay, subject to approval. Retain the current production rating method.** The group likelihood preserves all observed comparisons. Independent posterior calculations support the implementation, and the small replay can answer a concrete question about the candidate cutoff. Interior ties make this implementation too costly to recommend a full replay on the strength of T1–T3 alone. The supplied handoff found that reversing tied seats changed the combined candidate family from ten to nine. The effect of marginalizing those seats is still unknown.

## T1. Observation and posterior

Take the recorded official winner of a completed game as singleton block 1. Partition the remaining seats by exact final score and sort those blocks by decreasing score. The winner remains first even if a loser has the same score. For successive blocks impose min(P in upper block) > max(P in lower block). Transitivity gives all comparisons across blocks. Continuous performances have zero probability of exact equality.

Given independent filtered skill priors, let the current pre-game skill have variance v_i = sigma_i² + tau² and mean mu_i. Conditional on skill S_i, let performance P_i have distribution N(S_i, beta²), independently across players. Thus its predictive variance is c_i² = v_i + beta². The likelihood given skills is the integral of the independent conditional performance densities over the block-order event E. Its prior predictive mass Z integrates the independent N(mu_i, c_i²) densities over E. E is a disjoint union, up to zero-mass boundaries, of its compatible strict orders. Their posterior contributions are weighted by their individual predictive probabilities, which generally differ with heterogeneous priors.

This is a partial observation of a latent ranking. It treats the score-coarsening mechanism as ignorable given the observed comparisons. It does not model the probability of a zero score or the frequency of a particular tie pattern. A full generative model of final scores could extract different information. A conventional draw instead supplies a latent distance bound requiring a justified margin. The 500-point entry rule gives a concrete reason to avoid interpreting equal zeros that way. The underlying Gaussian skill/performance and strict-order model follows [Herbrich, Minka and Graepel (2006)](https://proceedings.neurips.cc/paper_files/paper/2006/file/f44ee263952e65b3610b8ba51229d1f9-Paper.pdf).

### Computing the event mass

Write F_i and f_i for the predictive performance CDF and density. Work upwards from the lowest group. Let H_g(y) be the probability that all performances from block g down are below y and satisfy their mutual block order. For the bottom block B, H_B(y) = product of F_i(y) over its members. For an interior block G, condition on its minimum x and the player i attaining it. Every other member j must lie between x and y. This gives

```text
H_G(y) = integral from -infinity to y of
         H_next(x) sum_{i in G} f_i(x) product_{j in G, j != i} [F_j(y) - F_j(x)] dx
Z      = integral of f_winner(y) H_second(y) dy.
```

Each configuration contributes exactly once through its minimum. A singleton reduces to a cumulative integral. An eleven-loser bottom group needs only eleven CDFs per node. No step in the candidate enumerates permutations.

Gaussian differentiation of Z gives the exact marginal skill moments for one game with the stated independent priors. In the following formulas D_i differentiates log Z with respect to a shift of mu_i measured in units of c_i, holding all variances fixed.

```text
E[S_i | E]   = mu_i + (v_i / c_i) D_i log Z
Var[S_i | E] = v_i + (v_i / c_i)² D_i² log Z
```

Here D_i log Z equals the conditional mean of standardized performance and D_i² log Z equals its conditional variance minus one. The formulas follow by differentiating the normal density and conditioning skill on performance. Unequal prior means and variances enter both the event weights and the regression from performance to skill.

The pilot approximates the integrals on a common finite grid spanning all means plus/minus 14 predictive SDs. It uses composite Simpson panels, a terminal 3/8 panel for odd prefix lengths and a trapezoid for the first interval. CDF differences use the survival function in the upper tail. A five-point centered stencil with step 0.003 differentiates log Z on the same grid. Within each block a canonical traversal by prior parameters and reuse of identical-prior moments enforce seat equivariance. For sequential use, carry each marginal forward as an independent Gaussian. That projection loses cross-player correlations and higher moments. Even exact one-game integration would not yield an exact joint posterior across games.

With singleton groups the event is exactly the existing zero-margin strict-order likelihood. Production trueskill 0.4.5 uses approximate Gaussian message passing. The two numerical updates can consequently differ on the same strict event. Use the existing env.rate on every fully observed table in a small replay. On tied tables a strict quadrature control can distinguish the effect of changing the likelihood from the effect of changing the inference algorithm.

## T2. Independent verification

[Predeclared protocol](protocol.md) established absolute tolerances of 0.001 rating points, 0.01 points squared, 0.0001 in log probability and 1e-8 for moment equivariance. beta = 4.166667 and tau = 0.1 throughout. All nine cases passed, including finite positive variances. The score-group constructor also passed a check with an official winner sharing a score and two separate loser groups.

The small oracle enumerates compatible orders **only for verification**. For each order it integrates successive strict-prefix probabilities from the lowest player upward by adaptive DOP853, carrying standardized first and second performance moments as additional integrals. It sums unnormalized masses and moments before normalizing and regressing onto skills. No candidate grid, minimum-block kernel or numerical derivative enters the oracle. For the upset, an independent adaptive one-dimensional integral conditions on the winner and uses Gaussian truncated moments, log CDFs and a fixed rescaling of the integrand. These are numerical evaluations of exact integral identities.

| Case | Absolute log Z error | Max mean error | Max variance error |
|---|---:|---:|---:|
| Equal priors, pair of losers | 9.8e-15 | 1.5e-13 | 1.7e-9 |
| Unequal priors, pair | 1.9e-14 | 5.7e-13 | 5.1e-9 |
| Equal priors, triple | 2.3e-14 | 6.5e-13 | 3.4e-9 |
| Unequal priors, triple | 1.2e-13 | 2.0e-12 | 1.4e-9 |
| Interior pair above singleton | 5.1e-8 | 2.8e-6 | 2.0e-5 |
| Two ordered pairs below winner | 2.9e-7 | 1.2e-6 | 1.6e-5 |
| Distinct pair | 1.4e-14 | 5.8e-13 | 1.9e-9 |
| Distinct four | 2.8e-7 | 3.8e-6 | 4.2e-5 |
| Rare upset above tied pair | 1.5e-14 | 2.8e-12 | 1.7e-8 |

All permutations within all small tied blocks returned identical means and variances by player. For three equal priors (25, 8²), the verified means were 31.00522, 21.99739, 21.99739 and the variances were 41.82785, 48.05406, 48.05406. Against the same strict reference, production EP differed by at most 0.00336 points and 0.09376 points squared in this fixture. Changing from the exact strict event to the exact unordered event moved a marginal mean by 3.00261 points and a variance by 11.80513 points squared. On the distinct four-player case the exact statistical-model difference was zero and the EP differences were 0.00244 and 0.03160. These single-game comparisons do not measure accumulated replay error.

In the rare upset the winner started 92 points below one opponent, over eleven predictive difference SDs. Log Z was -87.603. This checks a rare event with unequal means. The pilot still forms products in floating point and ultimately takes the log of an ordinary probability. Farther into the tails these operations can underflow, and grid size grows with the spread of the priors. Invalid results raise an error. There is no certified error bound for arbitrary priors or evidence about long-run calibration.

## T3. Measured cost

One Windows 11 process per fixture/kernel on an AMD Ryzen 7 3700X, Python 3.12.10, NumPy 2.3.5 and SciPy 1.15.3. Synthetic input tuples use heterogeneous means 20–30 and SDs 4–8. Repeats reset the prior. After warmup the reported statistic is the median of three batch-average wall times. Batches contain 12 calls for strict, bottom pair and eleven-loser bottom fixtures, two for the others. The baseline calls production's env.rate on prepared singleton teams and strict ranks. The pilot starts from prepared blocks. Neither timer includes reading scores, grouping, state persistence or checkpointing. Raw batches, traced peak allocations, process working sets and refinement deltas are in [benchmark.json](benchmark.json).

| Players | Strict ms | Bottom pair ms | Interior pair ms |
|---:|---:|---:|---:|
| 2 | 0.14 | — | — |
| 3 | 0.39 | 0.83 | — |
| 4 | 0.51 | 1.71 | 55.31 |
| 5 | 0.72 | 2.51 | 63.42 |
| 6 | 1.03 | 3.56 | 80.76 |
| 8 | 1.51 | 7.30 | 185.24 |
| 10 | 2.42 | 11.52 | 202.99 |
| 12 | 2.52 | 15.72 | 177.66 |

An interior pair sits immediately below the winner with distinct lower scores. At twelve players a bottom triple took 14.87 ms, an eleven-loser bottom block took 5.15 ms, and a winner over groups of five and six took 625.07 ms. The all-bottom fixture is cheaper than a bottom pair because it removes nine ordered boundaries. At twelve players the traced per-call peaks were 0.05 MiB strict, 0.37 MiB bottom pair, 35.99 MiB interior pair, 0.28 MiB eleven-loser bottom and 22.89 MiB for groups of five and six. Peak working sets ranged from 75.5 to 111.4 MiB across these fixtures with approximately 75 MiB already resident. Measurements cover the kernel process only.

The first grid (12 intervals per narrowest predictive SD) missed the log Z refinement gate on three long twelve-player orderings, with differences up to 1.73e-4. Both rating-moment gates passed. The final grid uses 18 intervals per narrowest SD for seven or more blocks and 12 otherwise. Against doubled resolution all five twelve-player tied fixtures passed, with maximum differences of 3.19e-5 in log Z, 7.09e-5 in means and 2.05e-4 in variances. This is a refinement check on the same method. Independent posterior verification is confined to the small tables.

For M grid nodes each singleton boundary is linear in M. A bottom block of size b costs O(bM). A dense interior kernel of size b costs O(b²M²) to construct and O(M²) to apply. With r interior tied blocks and maximum interior tie size b, grid storage is O((r+b)M² + kM), dropping to O(kM) in their absence. Up to 4k+1 mass evaluations reuse unaffected kernels. This explains both the large spread in times and why group position matters more than tie size alone.

## Estimated cost of one full rating pass

Use the supplied 77,812,440 completed games across both 106/107 roots and tie rates of 0%, 3.4%, 7.4%, 12.5%, 18.5%, 31.9%, 45.9% and 58.9% in ascending table size. For N_k games per size and tie frequency p_k, sum N_k times [(1-p_k) times strict cost + p_k times assumed tied cost]. Divide total milliseconds by 86,400,000 for serial elapsed days. Each game is updated once. Additional screening passes, I/O, orchestration and reporting would add cost.

The handoff supplies neither counts per k nor a complete distribution of block shapes. The following scenarios vary both. The first tie-cost scenario assigns all tied games bottom-pair cost, except that 17.4% of **all** twelve-player games get bottom-triple cost to represent ties of at least three. The other scenarios move the stated fraction of remaining pair proxies at k >= 4 to interior-pair cost. At twelve players 73.8% of tied games have at least two zero-score losers. A zero tie can coexist with another interior tie, so this statistic cannot identify the costly interior share.

| Assumed game counts across k | Strict only | Bottom proxies | 25% of pair proxies interior | All eligible pair proxies interior |
|---|---:|---:|---:|---:|
| Equal counts | 1.04 days | 2.67 days | 9.36 days | 29.43 days |
| Counts proportional to 1/k (equal seat exposures) | 0.66 days | 1.39 days | 4.77 days | 14.90 days |

These are scenario estimates for sequential kernels on the benchmark host. They are neither historical runtime measurements nor bounds. Costlier mixed groups, changing prior widths or a different workload mix can move the result outside this range. At four and five players, the bottom-proxy estimates are respectively 0.17 and 0.26 hours per million completed games. Assigning all ties at those sizes the measured interior-pair cost gives approximately 1.27 and 2.38 hours per million. This supports a small, bounded replay without committing to a production-scale exercise.

## Decision and reproducibility

If approved, compare the small fixed historical candidate cutoff and combined candidate family with the existing strict baseline, maintaining recorded winner identity, game order and strict updates on fully observed tables. Record time by block shape during that replay. The decision-relevant outcome is whether eligibility changes. The earlier reversal experiment's high overall correlation did not resolve that question. If the small replay shows little consequential change, the proportionate choice is to retain production. If a material cutoff effect justifies further work, consider a specialized interior-pair integral or direct moment propagation to remove repeated finite differences, validated against this oracle. No optimization or historical replay is needed to reach the present decision.

From the repository root in PowerShell, the isolated checks are:

```powershell
.\.venv\Scripts\python pilots/phase_6c_t/verify.py
.\.venv\Scripts\python pilots/phase_6c_t/benchmark.py
```

The benchmark writes its new measurements to `scratch/benchmark.json`; the adjacent `benchmark.json` records the accepted T3 run. The work used the clean f9d8c9ec baseline, supplied historical findings and synthetic rating/outcome tuples. [Phase 6C-T closeout](../README.md)
