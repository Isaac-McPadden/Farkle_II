# Phase 6C-C2 calibration protocol

## Model and method

The marginal unit is one completed shuffle schedule for one fixed strategy,
root, and player count. A strategy that occurs once in the authenticated
roster has one attempted exposure per shuffle. A uniform roster permutation
assigns its seat and opponents with the same distribution at every shuffle.
Independent permutation and game randomness across semantic shuffle coordinates
is the Monte Carlo model. The pseudorandom streams are deterministic conditional
on the seed. A safety stop contributes zero wins and one exposure. Limit
overrides that vary by coordinate can break identical distribution.

Evaluate the 95% equal-tailed exact binomial interval (Clopper–Pearson).
Missing design evidence, nonunit roster support, or an alternate game profile
uses the descriptive fallback. Batch spreads and joint resampling remain
diagnostics. The interval is marginal and pointwise.

## Acceptance criteria declared before execution

- Independently invert binomial tail probabilities for zero, one, and their
  success/failure mirrors at n = 20, 100, and 4,300, plus interior counts
  (10/20, 20/100, 1,290/4,300). Each endpoint must agree within 2e-12.
  Zero exposure must return unavailable bounds. Zero wins with positive
  support must have a nonzero upper endpoint.
- For each n = 20, 100, 4,300 sum the exact binomial mass of integer counts
  whose intervals cover p. Use p = 0, 1/(10n), 1/n, 1/4300, 0.1, 0.3,
  0.5 and the complements. Require coverage >= 0.95 − 2e-12 and coverage
  in [0, 1] to summation tolerance. The n = 4,300, p = 1/4300 witness
  includes the zero/one-win probabilities and the legacy batch undercoverage
  as context. There is no Monte Carlo error for the exact enumerations.
- Use 6,000 independent synthetic repeats per scenario. Each shuffle selects
  one of the 24 ordered permutations of four strategies uniformly and splits
  it into two tables of two. Each table has a single stochastic outcome shared
  by both seats. In the rare scenario the table completes with probability
  2/4300 and has an equal-probability winner when complete (4,300 shuffles
  per repeat). In the moderate scenario completion is 0.8 and the probability
  of a seat-1 win given completion is its strength divided by the total table
  strength, using strengths (1, 2, 4, 8) (100 shuffles per repeat).
  Failure to complete makes both seats lose. Use PCG64DXSM with the explicit
  seed 6202602 and scenario/repeat coordinates. Enumerate the 24 permutations
  and all table outcomes independently to get the marginal truth and shuffle
  covariance. For every strategy, compare coverage to exact binomial coverage
  and empirical win means to the exact marginal. Compare the rare scenario's
  zero/one count frequencies to the binomial probabilities. Require each
  discrepancy to be at most four theoretical MCSEs, plus 1/6000 for a
  frequency or coverage estimate. For frequency q the MCSE is
  sqrt(q(1-q)/6000); for the rate it is sqrt(p(1-p)/(n*6000)).
- Check both the sum and the difference of strategies 0 and 1 in the moderate
  scenario. Compute the variance of a 100-shuffle sample mean from the exact
  joint distribution and compare it to empirical replicate variance within four
  MCSEs. Use the sample-variance MCSE from the exact second and fourth central
  moments of a 100-shuffle mean. Require that dropping covariance gives a
  variance outside that tolerance for each contrast. Use an exact paired versus
  independently resampled enumeration on a compact fixture to test the direction
  of dependence effects. These checks qualify preservation of joint support for
  diagnostics; they carry no joint interval or family-wise coverage claim.
- Use the descriptive fallback if any marginal acceptance criterion fails.
  Record wall time and measured coverage and MCSE by scenario; no production
  games or retained evidence enter these checks.


## Results

Run with the root environment using
`python -m tests.helpers.rare_event_calibration`. The maximum endpoint error
against direct binomial-tail inversion was 2.78e-16. Exact coverage ranged
from 95.0856% to 100% across the declared grid. At n = 4,300 and p = 1/4300,
coverage was 98.1026%, with zero- and one-win probabilities of 36.7837% and
36.7922%. The Phase 6B historical batch-interval coverage at that point was
62.8%.

| Scenario | Exact coverage | Coverage across the four simulated strategies | Coverage MCSE |
| --- | ---: | ---: | ---: |
| Rare, 4,300 shuffles | 98.10% | 97.78?98.27% | 0.176 percentage points |
| Moderate, 100 shuffles | 95.90?96.73% | 96.10?96.63% | 0.230?0.256 percentage points |

In the rare tournament, the zero-win frequencies ranged from 36.62% to
38.07% and the one-win frequencies from 35.95% to 37.57%. The MCSE was about
0.623 percentage points for each frequency. All four strategy rates and
coverage estimates met the predeclared tolerances.

For strategies 0 and 1 in the moderate case, exact variances for the sum
and difference of attempted-win rates were 0.00282803 and 0.00437035.
Observed variances were 0.00287336 and 0.00438438, with MCSEs of 0.00005149
and 0.00007965. Dropping covariance gives 0.00359919 for both. The compact
regression enumerates all joint resamples and independently resampled
columns to verify the direction of both errors.

The calibration took about 2.1 seconds. It qualified the marginal interval
under the shuffle model. It evaluated the dependence structure in the
synthetic design and did not establish joint coverage, empirical independence
of a deterministic seed, or a guarantee for arbitrary game profiles.
