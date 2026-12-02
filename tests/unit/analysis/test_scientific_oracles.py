"""Independent finite references for the Phase 6C qualification."""

from itertools import combinations, permutations, product

import numpy as np

from farkle.analysis.dominance import _graph_structure
from farkle.analysis.h2h_inference import _holm_adjust
from farkle.utils.random import h2h_player_rng, tournament_player_rng


def test_holm_matches_closed_bonferroni() -> None:
    grid = (0.0, 0.005, 0.01, 0.02, 0.5, 1.0)
    for size in range(1, 5):
        intersections = [
            subset for n in range(1, size + 1) for subset in combinations(range(size), n)
        ]
        for p in product(grid, repeat=size):
            expected = [
                max(
                    min(1.0, len(subset) * min(p[j] for j in subset))
                    for subset in intersections
                    if hypothesis in subset
                )
                for hypothesis in range(size)
            ]
            adjusted, positions = _holm_adjust(np.array(p))
            np.testing.assert_array_equal(adjusted, expected)
            assert list(np.argsort(positions)) == sorted(range(size), key=p.__getitem__)


def test_every_oriented_four_node_graph_matches_reachability() -> None:
    nodes = {"2", "10", "11", "99"}
    pairs = tuple(combinations(sorted(nodes), 2))
    for choices in product((-1, 0, 1), repeat=len(pairs)):
        edges = {
            pair if choice == 1 else (pair[1], pair[0])
            for pair, choice in zip(pairs, choices, strict=True)
            if choice
        }
        reachable = edges | {(node, node) for node in nodes}
        for via in nodes:
            reachable |= {
                (a, b)
                for a, b in product(nodes, repeat=2)
                if (a, via) in reachable and (via, b) in reachable
            }
        groups = {
            frozenset(b for b in nodes if (a, b) in reachable and (b, a) in reachable)
            for a in nodes
        }
        fronts = {
            v: max(
                length + 1
                for length in range(len(nodes))
                for prefix in permutations(nodes - {v}, length)
                if all(
                    (a, b) in reachable and (b, a) not in reachable
                    for a, b in zip(prefix, (*prefix[1:], v), strict=False)
                )
            )
            for v in nodes
        }
        observed = _graph_structure(nodes, edges, "qualification")
        assert observed.fronts == fronts
        assert {frozenset(cycle) for cycle in observed.cycles} == {
            group for group in groups if len(group) > 1
        }
        for group in groups:
            if len(group) == 1:
                assert observed.cycle_groups[next(iter(group))] is None
            else:
                identifiers = {observed.cycle_groups[v] for v in group}
                assert len(identifiers) == 1 and None not in identifiers


def test_tournament_and_h2h_rng_high_words_use_semantic_owners() -> None:
    root = 3 * 2**32 + 11
    shuffle_or_pair = 5 * 2**32 + 13
    game_or_attempt = 7 * 2**32 + 17
    tournament_words = [2, 103, 11, 3, 4, 0, 13, 5, 0, 0, 0, 0, 17, 7, 1, 0, 0, 0]
    h2h_words = [2, 203, 11, 3, 2, 0, 0, 0, 13, 5, 1, 0, 17, 7, 1, 0, 0, 0]
    tournament = tournament_player_rng(
        root_seed=root, k=4, shuffle_index=shuffle_or_pair, game_index=game_or_attempt, seat_index=1
    )
    h2h = h2h_player_rng(
        root_seed=root,
        pair_id=shuffle_or_pair,
        order=1,
        attempt_index=game_or_attempt,
        seat_index=1,
    )
    for observed, words in ((tournament, tournament_words), (h2h, h2h_words)):
        expected = np.random.Generator(np.random.PCG64DXSM(np.random.SeedSequence(words)))
        assert observed.bytes(128) == expected.bytes(128)
