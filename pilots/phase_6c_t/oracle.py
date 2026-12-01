"""Independent oracle: propagate marked strict-order integrals with adaptive RK."""

import itertools

import numpy as np
from scipy.integrate import quad_vec, solve_ivp
from scipy.special import log_ndtr


def reference(mu, sigma, blocks, beta, tau):
    m = np.array(mu)
    v = np.square(sigma) + tau**2
    s = np.sqrt(v + beta**2)
    k = len(m)
    lo, hi = min(m - 16 * s), max(m + 16 * s)
    total = np.zeros(1 + 2 * k)
    for perm in itertools.product(*(itertools.permutations(g) for g in reversed(blocks))):
        order = np.array(sum(perm, ()))
        start = np.zeros((k + 1, 1 + 2 * k))
        start[0, 0] = 1

        def rhs(x, y, order=order, shape=start.shape):
            values = y.reshape(shape)
            z = (x - m[order]) / s[order]
            pdf = np.exp(-z * z / 2) / (np.sqrt(2 * np.pi) * s[order])
            dy = np.zeros_like(values)
            dy[1:] = values[:-1] * pdf[:, None]
            idx = np.arange(k)
            dy[1 + idx, 1 + order] = dy[1:, 0] * z
            dy[1 + idx, 1 + k + order] = dy[1:, 0] * z**2
            return dy.ravel()

        sol = solve_ivp(
            rhs,
            (lo, hi),
            start.ravel(),
            method="DOP853",
            rtol=2e-12,
            atol=1e-14,
            max_step=min(s) / 2,
        )
        assert sol.success
        total += sol.y[-total.size :, -1]
    p = total[0]
    ez, ez2 = np.split(total[1:] / p, 2)
    return np.log(p), m + v / s * ez, v * beta**2 / s**2 + (v / s) ** 2 * (ez2 - ez**2)


def rare_reference(mu, sigma, beta, tau):
    """Integrate over winner, condition losers analytically on left truncation."""
    m = np.array(mu)
    v = np.square(sigma) + tau**2
    s = np.sqrt(v + beta**2)

    def integrand(x):
        z = (x - m) / s
        logpdf = -0.5 * z * z - 0.5 * np.log(2 * np.pi)
        logcdf = log_ndtr(z[1:])
        mills = np.exp(logpdf[1:] - logcdf)
        ez = np.r_[z[0], -mills]
        ez2 = np.r_[z[0] ** 2, 1 - z[1:] * mills]
        weight = np.exp(200 + logpdf[0] - np.log(s[0]) + sum(logcdf))
        return weight * np.r_[1, ez, ez2]

    vals, _ = quad_vec(integrand, min(m - 20 * s), max(m + 20 * s), epsrel=1e-12)
    ez, ez2 = np.split(vals[1:] / vals[0], 2)
    return np.log(vals[0]) - 200, m + v / s * ez, v * beta**2 / s**2 + (v / s) ** 2 * (ez2 - ez**2)
