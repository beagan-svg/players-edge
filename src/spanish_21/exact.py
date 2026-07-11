"""Exact finite-shoe components for count derivation.

The simulator remains the fast Monte Carlo validation harness. This module is
the beginning of the finite-shoe EV layer that should drive effect-of-removal
and count-tag derivation. It deliberately starts with dealer recursion and
standing-hand EV because those pieces are tractable, cacheable, and easy to
validate independently.
"""

from __future__ import annotations

from functools import cache

from spanish_21.config import GameConfig
from spanish_21.simulator import (
    DEALER_BLACKJACK,
    RANK_LIST,
    VALUE_BY_RANK,
    hand_value,
    is_blackjack,
    is_rank_bonus_21,
    rank_bonus_multiplier,
)

RankCounts = tuple[int, ...]
OutcomeDistribution = tuple[tuple[int, float], ...]


def fresh_rank_counts(deck_count: int) -> RankCounts:
    """Return rank counts for a Spanish shoe with ``deck_count`` decks."""
    if deck_count < 1:
        raise ValueError("deck_count must be positive")
    return tuple([deck_count * 4] * len(RANK_LIST))


def total_cards(rank_counts: RankCounts) -> int:
    return sum(rank_counts)


def rank_index(rank: str) -> int:
    try:
        return RANK_LIST.index(rank)
    except ValueError as error:
        raise ValueError(f"invalid rank: {rank}") from error


def remove_rank(rank_counts: RankCounts, rank: str) -> RankCounts:
    index = rank_index(rank)
    if rank_counts[index] <= 0:
        raise ValueError(f"rank {rank} is not available")
    next_counts = list(rank_counts)
    next_counts[index] -= 1
    return tuple(next_counts)


def draw_probabilities(rank_counts: RankCounts) -> tuple[tuple[str, float], ...]:
    total = total_cards(rank_counts)
    if total <= 0:
        return ()
    return tuple(
        (rank, count / total)
        for rank, count in zip(RANK_LIST, rank_counts, strict=True)
        if count > 0
    )


def dealer_should_hit_exact(card_tuple: tuple[str, ...], config: GameConfig) -> bool:
    total, is_soft = hand_value(card_tuple)
    return total < 17 or (total == 17 and is_soft and config.dealer_hits_soft_17)


@cache
def _dealer_tail_by_value(
    total: int,
    soft_ace_count: int,
    rank_counts: RankCounts,
    dealer_hits_soft_17: bool,
) -> OutcomeDistribution:
    config = GameConfig(dealer_hits_soft_17=dealer_hits_soft_17)
    if total > 21:
        return ((22, 1.0),)
    is_soft = soft_ace_count > 0
    if not (total < 17 or (total == 17 and is_soft and config.dealer_hits_soft_17)) or total_cards(rank_counts) == 0:
        return ((total, 1.0),)

    outcome_by_total: dict[int, float] = {}
    for rank, probability in draw_probabilities(rank_counts):
        next_total = total + VALUE_BY_RANK[rank]
        next_soft_ace_count = soft_ace_count + (1 if rank == "A" else 0)
        while next_total > 21 and next_soft_ace_count:
            next_total -= 10
            next_soft_ace_count -= 1
        next_counts = remove_rank(rank_counts, rank)
        for outcome, tail_probability in _dealer_tail_by_value(
            next_total,
            next_soft_ace_count,
            next_counts,
            dealer_hits_soft_17,
        ):
            outcome_by_total[outcome] = (
                outcome_by_total.get(outcome, 0.0) + probability * tail_probability
            )
    return tuple(sorted(outcome_by_total.items()))


def _dealer_value_state(cards: tuple[str, ...]) -> tuple[int, int]:
    total, is_soft = hand_value(cards)
    return total, 1 if is_soft else 0


def exact_dealer_outcome_distribution(
    dealer_upcard: str,
    rank_counts_after_upcard: RankCounts,
    config: GameConfig,
    peek_no_blackjack: bool = False,
) -> OutcomeDistribution:
    """Return exact dealer outcome probabilities from the remaining rank counts.

    ``rank_counts_after_upcard`` must already exclude the upcard. When
    ``peek_no_blackjack`` is true, hole-card ranks that would have produced a
    dealer blackjack are conditioned out.
    """
    rank_index(dealer_upcard)
    outcome_by_total: dict[int, float] = {}
    hole_candidates = []
    for rank, probability in draw_probabilities(rank_counts_after_upcard):
        if peek_no_blackjack and is_blackjack((dealer_upcard, rank)):
            continue
        hole_candidates.append((rank, probability))

    normalizer = sum(probability for _, probability in hole_candidates)
    if normalizer <= 0:
        raise ValueError("no legal dealer hole cards remain after conditioning")

    for hole_rank, raw_probability in hole_candidates:
        probability = raw_probability / normalizer
        next_counts = remove_rank(rank_counts_after_upcard, hole_rank)
        if is_blackjack((dealer_upcard, hole_rank)):
            outcome_by_total[DEALER_BLACKJACK] = (
                outcome_by_total.get(DEALER_BLACKJACK, 0.0) + probability
            )
            continue
        total, soft_ace_count = _dealer_value_state((dealer_upcard, hole_rank))
        for outcome, tail_probability in _dealer_tail_by_value(
            total,
            soft_ace_count,
            next_counts,
            config.dealer_hits_soft_17,
        ):
            outcome_by_total[outcome] = (
                outcome_by_total.get(outcome, 0.0) + probability * tail_probability
            )
    return tuple(sorted(outcome_by_total.items()))


def exact_stand_ev(
    player_cards: tuple[str, ...],
    dealer_upcard: str,
    rank_counts_after_visible_cards: RankCounts,
    bet: float,
    config: GameConfig,
    peek_no_blackjack: bool = False,
    from_split: bool = False,
    bonus_allowed: bool = True,
) -> float:
    """Exact finite-shoe EV for standing with a non-busted hand."""
    player_total, _ = hand_value(player_cards)
    if player_total > 21:
        return -bet
    if is_blackjack(player_cards, from_split):
        return bet * 1.5
    if player_total == 21:
        if bonus_allowed and is_rank_bonus_21(player_cards):
            return bet * rank_bonus_multiplier(player_cards)
        if bonus_allowed and len(player_cards) >= 5:
            return bet * (3.0 if len(player_cards) >= 7 else 2.0 if len(player_cards) == 6 else 1.5)
        return bet

    ev = 0.0
    for dealer_total, probability in exact_dealer_outcome_distribution(
        dealer_upcard,
        rank_counts_after_visible_cards,
        config,
        peek_no_blackjack,
    ):
        if dealer_total == DEALER_BLACKJACK:
            ev -= bet * probability
        elif dealer_total > 21 or player_total > dealer_total:
            ev += bet * probability
        elif player_total < dealer_total:
            ev -= bet * probability
    return ev
