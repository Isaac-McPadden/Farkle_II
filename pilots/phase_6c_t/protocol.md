# Phase 6C-T predeclared verification protocol

Recorded before candidate implementation or evaluation. Test conditional skill moments
at beta 4.166667 and tau 0.1. For every player require absolute error in mean
<= 0.001 rating points and absolute error in variance <= 0.01 points squared.
Require absolute log event probability error <= 0.0001. Within-group permutations
must commute with the update to 1e-8 in both moments. Every variance must be
finite and positive. Test equal and heterogeneous two- and three-loser groups,
an interior tie and multiple tied groups, distinct 2- and 4-player results,
and an upset with a prior difference exceeding ten performance-difference SDs.
For twelve players compare doubled grid resolution under the same moment gates
as a convergence diagnostic. Failures remain reportable, not grounds for
relaxing tolerances. Strict production EP differences are descriptive.

Benchmark fixed synthetic rating/outcome tuples, one process, same priors for
each repeat. Report median wall time, memory, workload assumptions and excluded
costs. No historical observations. Keep the current strict update on distinct
outcomes in a prospective hybrid replay to isolate tie handling.
