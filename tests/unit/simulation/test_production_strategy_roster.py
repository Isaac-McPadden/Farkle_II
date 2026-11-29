"""Independent enumeration of the production design and its roster-local IDs."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

import pandas as pd
import pytest
from tests.unit.game.test_engine import fixed_rng

from farkle.config import AppConfig, SimConfig, apply_dot_overrides, load_app_config
from farkle.game.engine import FarklePlayer
from farkle.simulation.runner import _resolve_strategies, validate_workload
from farkle.simulation.simulation import generate_strategy_grid, simulate_one_game
from farkle.simulation.strategies import (
    StopAtStrategy,
    ThresholdStrategy,
    build_strategy_encoder,
    build_strategy_manifest,
    parse_strategy_identifier,
    random_threshold_strategy,
)
from farkle.utils.random import make_rng


def _reference(dice):
    enabled_first = (True, False)
    for smart, one in ((True, True), (True, False), (False, False)):
        for score_on, dice_on in product(enabled_first, repeat=2):
            both = score_on and dice_on
            favors = (
                ("score", "dice")
                if smart and both
                else ("dice" if dice_on and not score_on else "score",)
            )
            for score, threshold, hot, run_up, require, favor in product(
                range(200, 1351, 50) if score_on else (199,),
                dice if dice_on else (-1,),
                (False, True),
                enabled_first,
                enabled_first if both else (False,),
                favors,
            ):
                yield score, threshold, smart, one, score_on, dice_on, require, hot, run_up, favor


def _settings(s):
    return (
        s.score_threshold,
        s.dice_threshold,
        s.smart_five,
        s.smart_one,
        s.consider_score,
        s.consider_dice,
        s.require_both,
        s.auto_hot_dice,
        s.run_up_score,
        str(s.favor_dice_or_score),
    )


def test_complete_production_mapping_and_bank_reachability(tmp_path):
    cfg = load_app_config(Path(__file__).resolve().parents[3] / "configs/farkle_mega_config.yaml")
    strategies, count, _ = _resolve_strategies(cfg, None)
    expected = list(_reference(range(1, 6)))
    previous = list(_reference(range(5)))
    encoder = build_strategy_encoder()
    assert count == len(set(expected)) == len(expected) == 5160
    assert [s.strategy_id for s in strategies] == list(range(count))
    assert [_settings(s) for s in strategies] == expected
    assert sum(a == b for a, b in zip(previous, expected, strict=True)) == 300
    assert len(set(previous) & set(expected)) == 4188
    assert Counter(s.dice_threshold for s in strategies) == {
        -1: 300,
        **dict.fromkeys(range(1, 6), 972),
    }
    assert Counter(s.score_threshold for s in strategies) == {
        199: 72,
        **dict.fromkeys(range(200, 1351, 50), 212),
    }
    assert Counter((s.consider_score, s.consider_dice) for s in strategies) == {
        (True, True): 4800,
        (False, True): 60,
        (True, False): 288,
        (False, False): 12,
    }
    assert cfg.sim.n_players_list == [2, 3, 4, 5, 6, 8, 10, 12]
    assert [divmod(count, k) for k in cfg.sim.n_players_list] == [
        (n, 0) for n in (2580, 1720, 1290, 1032, 860, 645, 516, 430)
    ]
    validate_workload(cfg)
    path = tmp_path / "strategies.parquet"
    build_strategy_manifest(strategies).to_parquet(path, index=False)
    stored = pd.read_parquet(path)
    roll = fixed_rng([2, 2, 2, 2, 2, 3])
    for sid, strategy in enumerate(strategies):
        assert encoder.encode_strategy(strategy) == sid
        assert parse_strategy_identifier(sid, encoder=encoder) == strategy
        assert parse_strategy_identifier(sid, manifest=stored) == strategy
        player = FarklePlayer("P", strategy, rng=roll)
        player.take_turn(target_score=10_000)
        assert (player.score, player.n_rolls, player.has_scored) == (2000, 1, True)


@pytest.mark.parametrize("plain, heuristic", [(True, False), (False, True), (True, True)])
def test_named_roster_reservations_and_manifest_round_trip(tmp_path, plain, heuristic):
    args = {"include_stop_at": plain, "include_stop_at_heuristic": heuristic}
    roster, rows = generate_strategy_grid(**args)
    encoder = build_strategy_encoder(**args)
    names = {
        5160 + 4 * int(smart) + i: f"stop_at_{threshold}" + ("_heuristic" if smart else "")
        for smart, enabled in ((False, plain), (True, heuristic))
        if enabled
        for i, threshold in enumerate((350, 400, 450, 500))
    }
    ids = [*range(5160), *names]
    assert rows["strategy_id"].tolist() == [s.strategy_id for s in roster] == ids
    assert len(set(ids)) == 5160 + 4 * (int(plain) + int(heuristic))
    path = tmp_path / "named.parquet"
    build_strategy_manifest(roster).to_parquet(path, index=False)
    manifest = pd.read_parquet(path)
    for strategy in roster[5160:]:
        assert isinstance(strategy, StopAtStrategy)
        sid = encoder.encode_strategy(strategy)
        assert sid == strategy.strategy_id and strategy.label == names[sid]
        for decoded in (
            parse_strategy_identifier(sid, encoder=encoder),
            parse_strategy_identifier(sid, manifest=manifest),
        ):
            assert isinstance(decoded, StopAtStrategy) and decoded == strategy


@pytest.mark.parametrize("values", [[0], [6], [-1], [True], [2.0], ["2"], [], [2, 2]])
def test_invalid_experiment_domains(values):
    for factory in (SimConfig, generate_strategy_grid, build_strategy_encoder):
        with pytest.raises(ValueError, match="dice_thresholds"):
            factory(dice_thresholds=values)
    with pytest.raises(ValueError, match="dice_thresholds"):
        apply_dot_overrides(AppConfig(), ["sim.dice_thresholds=" + json.dumps(values)])


def test_historical_mapping_precedes_current_encoder_and_cannot_start_a_new_game(tmp_path):
    encoder = build_strategy_encoder()
    from tests.helpers.artifact_sidecars import (
        make_authenticated_v3_config,
        publish_v3_strategy_manifest,
    )

    from farkle.simulation.strategies import parse_strategy
    from farkle.utils.artifact_contract import sidecar_path
    from farkle.utils.authenticated_contract import validate_authenticated_artifact_unbound

    definition = parse_strategy("Strat(200,0)[SD][FOFS][AND][-R]")
    definition.strategy_id = 0
    path = publish_v3_strategy_manifest(make_authenticated_v3_config(tmp_path), (definition,))
    before = path.read_bytes(), sidecar_path(path).read_bytes()
    validate_authenticated_artifact_unbound(path)
    historical = parse_strategy_identifier(0, manifest=pd.read_parquet(path), encoder=encoder)
    assert historical == definition
    assert (
        historical.dice_threshold == 0
        and parse_strategy_identifier(0, encoder=encoder).dice_threshold == 1
    )
    with pytest.raises(ValueError, match="dice_thresholds"):
        ThresholdStrategy(dice_threshold=0)
    with pytest.raises(ValueError, match="dice_thresholds"):
        simulate_one_game(strategies=[historical, ThresholdStrategy()], seed=7)
    with pytest.raises(ValueError, match="Conflicting strategy definitions"):
        build_strategy_manifest([historical, parse_strategy_identifier(0, encoder=encoder)])

    assert before == (path.read_bytes(), sidecar_path(path).read_bytes())


def test_explicit_grid_yaml_per_player_and_cli(tmp_path):
    config = tmp_path / "experiment.yaml"
    config.write_text("sim:\n  dice_thresholds: [2, 5]\n")
    cfg = load_app_config(config)
    assert cfg.sim.dice_thresholds == [2, 5]
    assert apply_dot_overrides(cfg, ["sim.dice_thresholds=[1, 3]"]).sim.dice_thresholds == [1, 3]
    assert apply_dot_overrides(cfg, ["sim.dice_thresholds=None"]).sim.dice_thresholds is None
    config.write_text("sim:\n  per_n:\n    '2':\n      dice_thresholds: [0, 1]\n")
    with pytest.raises(ValueError, match="dice_thresholds"):
        load_app_config(config)


def test_random_generation_covers_exact_active_domain():
    rng = make_rng(39)
    draws = [random_threshold_strategy(rng) for _ in range(512)]
    assert {s.dice_threshold for s in draws if s.consider_dice} == {1, 2, 3, 4, 5}
    assert {s.dice_threshold for s in draws if not s.consider_dice} == {-1}
