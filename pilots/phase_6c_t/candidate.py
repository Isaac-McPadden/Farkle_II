"""Bounded pilot. Blocks are ordered best to worst and begin with the official winner."""

import numpy as np
from scipy.integrate import simpson
from scipy.special import ndtr

BETA = 4.166667
TAU = 0.1
NORMALIZER = np.sqrt(2 * np.pi)


def score_groups(scores, official_winner):
    """Construct blocks for a completed game from its recorded winner seat."""
    if official_winner not in range(len(scores)):
        raise ValueError("Missing or invalid official winner")
    losers = {}
    for seat, score in enumerate(scores):
        if seat != official_winner:
            losers.setdefault(score, []).append(seat)
    return [[official_winner], *(losers[score] for score in sorted(losers, reverse=True))]


def prefix_weights(n):
    """Positive composite Simpson rows, with a terminal 3/8 panel for odd lengths."""
    rows = np.zeros((n, n))
    rows[1, :2] = 0.5
    for end in range(2, n):
        width = 3 if end % 2 else 2
        rows[end] = rows[end - width]
        panel = np.array([1, 3, 3, 1]) * 3 / 8 if width == 3 else np.array([1, 4, 1]) / 3
        rows[end, end - width : end + 1] += panel
    return rows


def grid_resolution(blocks):
    return 18 if len(blocks) >= 7 else 12


def update(mu, sigma, blocks, resolution=None):
    if resolution is None:
        resolution = grid_resolution(blocks)
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    if len(blocks[0]) != 1 or sorted(i for b in blocks for i in b) != list(range(len(mu))):
        raise ValueError("Expected a winner and ordered blocks partitioning the table")
    blocks = [sorted(group, key=lambda i: (mu[i], sigma[i])) for group in blocks]
    prior = sigma**2 + TAU**2
    sd = np.sqrt(prior + BETA**2)
    lo, hi = min(mu - 14 * sd), max(mu + 14 * sd)
    n = 2 * int(np.ceil((hi - lo) * resolution / (2 * min(sd)))) + 1
    grid = np.linspace(lo, hi, n)
    step = grid[1] - grid[0]
    weights = prefix_weights(n) * step if any(len(g) > 1 for g in blocks[1:-1]) else None
    z = (grid - mu[:, None]) / sd[:, None]

    def terms(i, shift):
        t = z[i] - shift
        return ndtr(t), ndtr(-t), np.exp(-0.5 * t**2) / (sd[i] * NORMALIZER)

    base = [terms(i, 0) for i in range(len(mu))]

    def factor(level, values):
        group = blocks[level]
        if level == len(blocks) - 1:
            return np.prod([values[i][0] for i in group], axis=0)
        if level == 0:
            return values[group[0]][2]
        if len(group) == 1:
            return values[group[0]][2]
        intervals = {}
        for i in group:
            cdf, sf, _ = values[i]
            intervals[i] = np.where(cdf[None, :] < 0.5, cdf[:, None] - cdf, sf - sf[:, None])
        density = np.zeros_like(weights)
        for i in group:
            term = values[i][2][None, :]
            for j in group:
                if i != j:
                    term = term * intervals[j]
            density += term
        return weights * density

    factors = [factor(level, base) for level in range(len(blocks))]

    def log_mass(active):
        below = active[-1]
        for kernel in reversed(active[1:-1]):
            if kernel.ndim == 2:
                below = np.einsum("ij,j->i", kernel, below)
            else:
                f = kernel * below
                below = np.zeros_like(f)
                below[1] = step * (f[0] + f[1]) / 2
                below[2::2] = np.cumsum(f[:-2:2] + 4 * f[1:-1:2] + f[2::2]) * step / 3
                below[3::2] = below[:-3:2] + (
                    f[:-3:2] + 3 * f[1:-2:2] + 3 * f[2:-1:2] + f[3::2]
                ) * (3 * step / 8)
        return np.log(simpson(active[0] * below, dx=step))

    log_z = log_mass(factors)
    mean, variance = mu.copy(), prior.copy()
    h = 0.003
    for level, group in enumerate(blocks):
        identical = {}
        for i in group:
            key = (mu[i], sigma[i])
            if key in identical:
                mean[i], variance[i] = identical[key]
                continue
            shifted = []
            for multiplier in (-2, -1, 1, 2):
                values, active = base.copy(), factors.copy()
                values[i] = terms(i, multiplier * h)
                active[level] = factor(level, values)
                shifted.append(log_mass(active) - log_z)
            a, b, c, d = shifted
            gain = prior[i] / sd[i]
            mean[i] += gain * (a - 8 * b + 8 * c - d) / (12 * h)
            variance[i] += gain**2 * (-a + 16 * b + 16 * c - d) / (12 * h**2)
            identical[key] = (mean[i], variance[i])
    if not np.isfinite([*mean, *variance, log_z]).all() or min(variance) <= 0:
        raise ArithmeticError("Invalid quadrature result")
    return log_z, mean, variance
