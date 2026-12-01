from itertools import permutations, product

import numpy as np
import trueskill
from candidate import BETA, TAU, score_groups, update
from oracle import rare_reference, reference

ENV = trueskill.TrueSkill(beta=BETA, tau=TAU, draw_probability=0)


def strict(mu, sigma):
    teams = [(ENV.create_rating(m, s),) for m, s in zip(mu, sigma, strict=False)]
    result = ENV.rate(teams, ranks=list(range(len(mu))))
    return np.array([[r.mu, r.sigma**2] for (r,) in result]).T


def main():
    assert score_groups([90, 40, 90, 40, 90], 2) == [[2], [0, 4], [1, 3]]
    cases = [
        ("equal pair tie", [25] * 3, [8] * 3, [1, 2]),
        ("unequal pair tie", [24, 32, 21], [5, 7, 3], [1, 2]),
        ("equal triple tie", [25] * 4, [8] * 4, [1, 3]),
        ("unequal triple tie", [27, 23, 29, 32], [4, 6, 8, 5], [1, 3]),
        ("interior pair", [24, 31, 22, 28], [3, 7, 9, 4], [1, 2, 1]),
        ("two pairs", [28, 20, 32, 29, 24], [5, 8, 4, 6, 7], [1, 2, 2]),
        ("distinct pair", [25, 31], [5, 8], [1, 1]),
        ("distinct four", [27, 23, 29, 32], [4, 6, 8, 5], [1] * 4),
        ("rare upset", [-46, 46, 43], [4] * 3, [1, 2]),
    ]
    passed = True
    for name, m, s, sizes in cases:
        g = np.split(np.arange(len(m)), np.cumsum(sizes)[:-1])
        ref = (
            rare_reference(m, s, BETA, TAU)
            if name == "rare upset"
            else reference(m, s, g, BETA, TAU)
        )
        out = update(m, s, g)
        err = np.array([np.max(np.abs(x - y)) for x, y in zip(ref, out, strict=False)])
        equ = 0
        for groups in product(*(permutations(a) for a in g)):
            order = np.array(sum(groups, ()))
            perm = update(np.array(m)[order], np.array(s)[order], g)
            equ = max(
                equ, *(np.max(abs(x[order] - y)) for x, y in zip(out[1:], perm[1:], strict=False))
            )
        ok = all(err <= [1e-4, 1e-3, 1e-2]) and equ <= 1e-8
        passed &= ok
        print(name, "logZ", ref[0], "errors", err, "equivariance", equ, "pass", ok)
        if name != "rare upset":
            strict_ref = reference(m, s, [[i] for i in range(len(m))], BETA, TAU)
            print(
                "  strict EP error",
                np.max(abs(strict(m, s) - strict_ref[1:]), axis=1),
                "exact model delta",
                np.max(abs(np.array(ref[1:]) - strict_ref[1:]), axis=1),
            )
        if name == "equal pair tie":
            print("  reference means/variances", ref[1:])
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
