# src/farkle/game/engine.py
"""Player and single-game engine for Farkle simulations.

High-level flow:
- ``FarkleGame.play`` drives the overall game loop until someone reaches the
  target score, then enforces the final-round rule that grants opponents one
  last turn.
- ``FarklePlayer.take_turn`` manages the intra-turn cycle of rolling, scoring,
  and consulting its strategy object.

The module keeps no global state; each ``FarklePlayer`` owns a dedicated RNG
compatible with :class:`numpy.random.Generator` seeded by the outer simulation
layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Dict, List, Sequence

from farkle.game.scoring import DiceRoll, default_score
from farkle.simulation.strategies import ThresholdStrategy
from farkle.utils.random import RngProtocol

__all__ = [
    "FarklePlayer",
    "PlayerStats",
    "GameStats",
    "GameMetrics",
    "FarkleGame",
    "TerminationStatus",
]

# Maximum number of rolls permitted in a single turn before aborting
ROLL_LIMIT: int = 1000


class TerminationStatus(StrEnum):
    """Closed set of successfully persisted game outcomes."""

    COMPLETED = "completed"
    SAFETY_LIMIT = "safety_limit"


# ---------------------------------------------------------------------------
# Player
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class FarklePlayer:
    """A single player in a Farkle game."""

    name: str
    strategy: ThresholdStrategy
    rng: RngProtocol = field(repr=False)
    score: int = 0
    has_scored: bool = False  # entered game (≥500) flag

    # counters
    n_turns: int = 0
    n_farkles: int = 0
    n_rolls: int = 0
    highest_turn: int = 0
    smart_five_uses: int = 0
    n_smart_five_dice: int = 0
    smart_one_uses: int = 0
    n_smart_one_dice: int = 0
    hot_dice_opportunities: int = 0
    actual_hot_dice_continuations: int = 0
    automatic_hot_dice_continuations: int = 0
    strategy_str: str = field(init=False, repr=False)

    def __post_init__(self):
        """Populate the cached strategy string used by ``repr``.

        ``dataclasses`` with ``slots=True`` do not allow setting attributes
        that aren't defined ahead of time.  ``strategy_str`` is created in the
        dataclass body but initialized here so ``FarklePlayer`` objects retain a
        stable textual representation even if the underlying strategy is
        mutated.
        """
        object.__setattr__(self, "strategy_str", str(self.strategy))

    # ----------------------------- helpers -----------------------------
    def _roll(self, n: int) -> DiceRoll:
        """Produce ``n`` dice using this player's RNG.

        Parameters
        ----------
        n : int
            Number of dice to roll.

        Returns
        -------
        DiceRoll
            List of integers in the range 1-6.
        """
        self.n_rolls += 1
        # ask for **one** uint32 with the classic 3-arg signature
        # Use the RNG directly so deterministic test generators work.
        return self.rng.integers(1, 7, size=n).tolist()

    def _score_roll(self, roll: DiceRoll, turn_score: int) -> tuple[int, int, bool]:
        """Evaluate a dice roll.

        Parameters
        ----------
        roll
            Sequence of dice faces from the last throw.
        turn_score
            Points already accumulated in the current turn.

        Returns
        -------
        tuple[int, int, bool]
            ``(points, dice_left, farkled)`` where ``points`` is the score for
            the roll, ``dice_left`` indicates how many dice remain (``6`` if the
            player scored with all dice), and ``farkled`` signals that no points
            were scored.
        """
        pts, used, reroll, d5, d1 = default_score(
            dice_roll=roll,
            turn_score_pre=turn_score,
            smart_five=self.strategy.smart_five,
            smart_one=self.strategy.smart_one,
            score_threshold=self.strategy.score_threshold,
            dice_threshold=self.strategy.dice_threshold,
            consider_score=self.strategy.consider_score,
            consider_dice=self.strategy.consider_dice,
            require_both=self.strategy.require_both,
            favor_dice_or_score=self.strategy.favor_dice_or_score,
            return_discards=True,
        )

        if pts == 0:
            self.n_farkles += 1
            return 0, 0, True

        if d5 > 0:
            self.smart_five_uses += 1
            self.n_smart_five_dice += d5
        if d1 > 0:
            self.smart_one_uses += 1
            self.n_smart_one_dice += d1

        next_dice = 6 if (used == len(roll) and reroll == 0) else reroll
        return pts, next_dice, False

    def _should_continue(
        self,
        *,
        turn_score: int,
        dice_left: int,
        final_round: bool,
        score_to_beat: int,
        target_score: int,
    ) -> bool:
        """Decide whether to keep rolling.

        Parameters
        ----------
        turn_score
            Points accumulated so far this turn.
        dice_left
            Number of dice remaining after scoring the last roll.
        final_round
            Whether the game is in the final round.
        score_to_beat
            Current leading score that must be surpassed in the final round.
        target_score
            Score that triggers the final round.

        Returns
        -------
        bool
            ``True`` if the player's strategy opts to roll again, ``False`` to
            bank the turn's points.
        """
        running_total = self.score + turn_score
        # A custom voluntary decide() must also respect entry and challenge rules.
        required = self.strategy.required_roll_decision(
            turn_score=turn_score,
            dice_left=dice_left,
            has_scored=self.has_scored,
            final_round=final_round,
            score_to_beat=score_to_beat,
            running_total=running_total,
        )
        if required is not None:
            return required

        return self.strategy.decide(
            turn_score=turn_score,
            dice_left=dice_left,
            has_scored=self.has_scored,
            score_needed=max(0, target_score - running_total),
            final_round=final_round,
            score_to_beat=score_to_beat,
            running_total=running_total,
        )

    # ------------------------------ turn --------------------------------
    def take_turn(
        self,
        target_score: int,
        *,
        final_round: bool = False,
        score_to_beat: int = 0,
    ) -> None:
        """Simulates a full turn for this player.

        Parameters
        ----------
        target_score : int
            Score that ends the game and triggers the final round.
        final_round : bool, optional
            Whether this turn occurs during the closing round.
        score_to_beat : int, optional
            Current leading score that must be surpassed in the final round.

        Returns
        -------
        None
            The player's internal state is updated in place.

        Raises
        ------
        RuntimeError
            If the number of rolls in this turn exceeds ``ROLL_LIMIT``.
        """
        self.n_turns += 1
        dice = 6
        turn_score = 0
        rolls_this_turn = 0
        hot_dice_pending = False

        while dice > 0:
            if rolls_this_turn >= ROLL_LIMIT:
                raise RuntimeError(f"Turn exceeded {ROLL_LIMIT} rolls - aborting.")
            if hot_dice_pending:
                self.actual_hot_dice_continuations += 1
                if self.strategy.auto_hot_dice:
                    self.automatic_hot_dice_continuations += 1
            roll = self._roll(dice)
            rolls_this_turn += 1
            pts, dice, bust = self._score_roll(roll, turn_score)
            if bust:
                turn_score = 0
                break

            turn_score += pts
            hot_dice_pending = pts > 0 and dice == 6
            if hot_dice_pending:
                self.hot_dice_opportunities += 1

            if not self._should_continue(
                turn_score=turn_score,
                dice_left=dice,
                final_round=final_round,
                score_to_beat=score_to_beat,
                target_score=target_score,
            ):
                break

        # After leaving the loop, check if this is our “entry turn"
        # (we need ≥500 to get on the board)
        if not self.has_scored and turn_score >= 500:
            self.has_scored = True

        # If we already had a "first‐500" in a previous turn, or just got it, bank the points
        if self.has_scored:
            self.score += turn_score
            self.highest_turn = max(self.highest_turn, turn_score)


# ---------------------------------------------------------------------------
# Game-level structures
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class GameStats:
    """Aggregate results of one game.

    Attributes
    ----------
    n_players
        Number of participants.
    table_seed
        Seed used for the table RNG.
    n_rounds
        Rounds played before a winner emerged.
    total_rolls
        Combined dice rolls for all players.
    total_farkles
        Total number of Farkles rolled.
    margin
        Points separating first and second place, or ``None`` when the safety
        limit prevented normal completion.
    termination_status
        Whether normal rules completed the game or the safety limit ended it.
    """

    n_players: int
    table_seed: int
    n_rounds: int
    total_rolls: int
    total_farkles: int
    margin: int | None
    termination_status: TerminationStatus = TerminationStatus.COMPLETED
    # per player and winner pulled into separate class, PlayerStats

    @property
    def hit_safety_limit(self) -> bool:
        """Return whether the game ended at the configured safety limit."""

        return self.termination_status is TerminationStatus.SAFETY_LIMIT


@dataclass(slots=True)
class GameMetrics:
    """Per-game statistics keyed by player name.

    Attributes
    ----------
    players
        Mapping from player name to :class:`PlayerStats`.
    game
        :class:`GameStats` summarizing the overall session.
    """

    players: Dict[str, PlayerStats]
    game: GameStats

    # Frequently used scalar views over the canonical nested statistics.
    @property
    def winner(self) -> str | None:
        """Return the unique normal-game winner, or ``None`` at the safety limit."""

        if self.game.termination_status is TerminationStatus.SAFETY_LIMIT:
            return None
        winners = [name for name, stats in self.players.items() if stats.rank == 1]
        if len(winners) != 1:
            raise ValueError(f"Completed game must have exactly one rank-1 player; got {winners}")
        return winners[0]

    @property
    def winning_score(self) -> int | None:
        """Final score achieved by the winner, or ``None`` at the safety limit."""

        winner = self.winner
        return None if winner is None else self.players[winner].score

    @property
    def n_rounds(self) -> int:
        """Number of rounds played in the game."""
        return self.game.n_rounds


@dataclass(slots=True)
class PlayerStats:
    """Statistics for a single player.

    Attributes
    ----------
    score
        Final score for the game.
    farkles
        Number of times the player farkled.
    rolls
        Dice rolls taken across all turns.
    n_turns
        Number of calls to :meth:`FarklePlayer.take_turn`, including zero-point turns.
    highest_turn
        Highest single-turn score.
    strategy
        Integer strategy identifier when available, otherwise a string representation.
    rank
        Finishing position (1 for the winner), or ``None`` at the safety limit.
    loss_margin
        Point difference from the winner (``0`` if they won), or ``None`` at
        the safety limit.
    smart_five_uses, n_smart_five_dice
        Counts for Smart-5 heuristic usage and dice removed.
    smart_one_uses, n_smart_one_dice
        Counts for Smart-1 heuristic usage and dice removed.
    hot_dice_opportunities
        Positive rolls that reset the next roll to six dice, including before banking.
    actual_hot_dice_continuations
        Six-dice rolls started after a reset in the same turn.
    automatic_hot_dice_continuations
        Actual continuations with the auto-hot-dice flag enabled, including compulsory rolls.
    hit_max_rounds
        Flag indicating the safety cap (``max_rounds``) aborted the game.
    """

    score: int
    farkles: int
    rolls: int
    n_turns: int
    highest_turn: int
    strategy: int | str
    rank: int | None  # 1 = winner; None when normal completion did not occur
    loss_margin: int | None  # 0 for winner, > 0 otherwise; None at safety limit
    smart_five_uses: int = 0
    n_smart_five_dice: int = 0
    smart_one_uses: int = 0
    n_smart_one_dice: int = 0
    hot_dice_opportunities: int = 0
    actual_hot_dice_continuations: int = 0
    automatic_hot_dice_continuations: int = 0
    hit_max_rounds: bool = False


class FarkleGame:
    """Driver for a *single* Farkle game."""

    def __init__(
        self,
        players: Sequence[FarklePlayer],
        *,
        target_score: int = 10_000,
        table_seed: int = 0,
    ) -> None:
        """Create a new game instance.

        Parameters
        ----------
        players : Sequence[FarklePlayer]
            Participants in turn order.
        target_score : int, optional
            Score that triggers the final round.
        table_seed : int, optional
            Seed for any table-level randomness.
        """
        self.players: List[FarklePlayer] = list(players)
        self.target_score: int = target_score
        self.table_seed = table_seed
        self.max_rounds_hit: bool = False

    # ---------------------------- gameplay -----------------------------
    def play(self, max_rounds: int = 200) -> GameMetrics:
        """Execute the game loop and return final statistics.

        Parameters
        ----------
        max_rounds : int, optional
            Safety cap on the number of rounds played.

        Returns
        -------
        GameMetrics
            Dataclass summarizing the winner and per-player stats.
        """
        final_round = False
        self.max_rounds_hit = False
        score_to_beat = self.target_score  # updated when someone triggers
        rounds = 0
        while rounds < max_rounds:
            rounds += 1
            for seat, player in enumerate(self.players):
                player.take_turn(
                    self.target_score,  # This is the end of game finish-line
                    final_round=final_round,
                    score_to_beat=score_to_beat,  # This is the post-game finish-line that can move based on player scores
                )
                # First trigger starts the final round
                if not final_round and player.score >= self.target_score:
                    final_round = True
                    score_to_beat = player.score
                    final_players = self.players[seat + 1 :] + self.players[:seat]
                    score_to_beat = self._run_final_round(final_players, score_to_beat)

                    break
            if final_round:
                break

        self.max_rounds_hit = (not final_round) and rounds >= max_rounds

        termination_status = (
            TerminationStatus.SAFETY_LIMIT if self.max_rounds_hit else TerminationStatus.COMPLETED
        )
        sorted_players = sorted(self.players, key=lambda pl: pl.score, reverse=True)
        if termination_status is TerminationStatus.COMPLETED:
            winner = sorted_players[0]
            runner = sorted_players[1] if len(sorted_players) > 1 else None
            ranks: dict[str, int | None] = {
                player.name: rank for rank, player in enumerate(sorted_players, start=1)
            }
            players_for_stats = sorted_players
        else:
            winner = None
            runner = None
            ranks = {player.name: None for player in self.players}
            players_for_stats = self.players

        players_block: Dict[str, PlayerStats] = {}
        for player in players_for_stats:
            strategy_id = getattr(player.strategy, "strategy_id", None)
            players_block[player.name] = PlayerStats(
                score=player.score,
                farkles=player.n_farkles,
                rolls=player.n_rolls,
                n_turns=player.n_turns,
                highest_turn=player.highest_turn,
                strategy=strategy_id if strategy_id is not None else str(player.strategy),
                rank=ranks[player.name],
                loss_margin=None if winner is None else winner.score - player.score,
                smart_five_uses=player.smart_five_uses,
                n_smart_five_dice=player.n_smart_five_dice,
                smart_one_uses=player.smart_one_uses,
                n_smart_one_dice=player.n_smart_one_dice,
                hot_dice_opportunities=player.hot_dice_opportunities,
                actual_hot_dice_continuations=player.actual_hot_dice_continuations,
                automatic_hot_dice_continuations=player.automatic_hot_dice_continuations,
                hit_max_rounds=self.max_rounds_hit,
            )

        game_block = GameStats(
            n_players=len(self.players),
            table_seed=self.table_seed,
            n_rounds=rounds,
            total_rolls=sum(player.n_rolls for player in self.players),
            total_farkles=sum(player.n_farkles for player in self.players),
            margin=None if winner is None else winner.score - (runner.score if runner else 0),
            termination_status=termination_status,
        )

        return GameMetrics(players_block, game_block)

    def _run_final_round(self, final_players: Sequence[FarklePlayer], score_to_beat: int) -> int:
        """Give each remaining player one last turn.

        Parameters
        ----------
        final_players
            Players who get a final chance to beat the trigger score.
        score_to_beat
            The current leading score at the start of the round.

        Returns
        -------
        int
            Updated score to beat after all final turns.
        """
        for player in final_players:
            # All other players have exactly one chance to overtake
            player.take_turn(
                target_score=self.target_score,
                final_round=True,
                score_to_beat=score_to_beat,
            )

            # Update bar so later players know what they must beat
            if player.score > score_to_beat:
                score_to_beat = player.score

        return score_to_beat
