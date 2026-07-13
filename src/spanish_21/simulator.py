"""Finite-shoe Spanish 21 game engine.

This module owns card/hand arithmetic, the cached infinite-deck basic-strategy
expected-value solver (conditioned on a failed dealer peek), count bookkeeping,
the play/settlement engine, and the deterministic ``simulate_session`` entry
point. The basic-strategy EV uses an infinite-deck approximation by design; the
session, card removal, bonuses, and settlement all use the finite shoe, and
count indices supply the composition deviations on top.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import cache

from spanish_21.config import CountSystem, GameConfig
from spanish_21.strategy import load_basic_strategy_table

RANK_LIST = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "J", "Q", "K"]
RANK_INDEX_BY_RANK = {rank: index for index, rank in enumerate(RANK_LIST)}
SUIT_LIST = ["clubs", "diamonds", "hearts", "spades"]
VALUE_BY_RANK = {
    "A": 11,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "J": 10,
    "Q": 10,
    "K": 10,
}
DEALER_BLACKJACK = 23


@dataclass(frozen=True, order=True)
class Card:
    rank: str
    suit: str = ""

    def __post_init__(self) -> None:
        if self.rank not in VALUE_BY_RANK:
            raise ValueError(f"invalid rank: {self.rank}")
        if self.suit and self.suit not in SUIT_LIST:
            raise ValueError(f"invalid suit: {self.suit}")


CardLike = Card | str


def card_rank(card: CardLike) -> str:
    return card.rank if isinstance(card, Card) else card


def card_suit(card: CardLike) -> str:
    return card.suit if isinstance(card, Card) else ""


@dataclass
class Hand:
    card_list: list[CardLike]
    bet: float
    doubled: bool = False
    double_count: int = 0
    surrendered: bool = False
    from_split: bool = False


@dataclass(frozen=True)
class DecisionContext:
    rank_counts: tuple[int, ...]
    cards_remaining: int
    cards_until_shuffle: int
    true_count: int
    running_count: float
    penetration_depth: float


def wager_at_risk(hand: Hand) -> float:
    return hand.bet / 2 if hand.surrendered else hand.bet


@dataclass(frozen=True)
class StrategyCandidate:
    name: str
    bet_by_true_count: tuple[tuple[int, int], ...]
    index_by_key: dict[str, int]
    insurance_true_count: int | None = None
    index_rule_list: tuple[tuple[str, str, str, int], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        thresholds = [threshold for threshold, _ in self.bet_by_true_count]
        if thresholds != sorted(thresholds) or len(thresholds) != len(set(thresholds)):
            raise ValueError("bet thresholds must be unique and increasing")
        if any(bet < 0 for _, bet in self.bet_by_true_count):
            raise ValueError("bet amounts cannot be negative")
        object.__setattr__(
            self,
            "index_rule_list",
            tuple(
                (*parse_index_key(key), threshold)
                for key, threshold in self.index_by_key.items()
            ),
        )


@dataclass(frozen=True)
class SessionResult:
    final_bankroll: float
    profit: float
    rounds: int
    ruined: bool = False
    minimum_bankroll: float = 0.0
    maximum_drawdown: float = 0.0


@cache
def _hand_value_by_rank_tuple(rank_tuple: tuple[str, ...]) -> tuple[int, bool]:
    total = sum(VALUE_BY_RANK[rank] for rank in rank_tuple)
    ace_count = rank_tuple.count("A")
    while total > 21 and ace_count:
        total -= 10
        ace_count -= 1
    return total, ace_count > 0


def hand_value(card_list: Iterable[CardLike]) -> tuple[int, bool]:
    """Return ``(best_total, is_soft)``, demoting aces from 11 to 1 to avoid busting."""
    if isinstance(card_list, tuple):
        return _hand_value_by_rank_tuple(card_list)
    if isinstance(card_list, list) and (not card_list or isinstance(card_list[0], str)):
        try:
            return _hand_value_by_rank_tuple(tuple(card_list))
        except KeyError:
            pass
    return _hand_value_by_rank_tuple(tuple(card_rank(card) for card in card_list))


def is_blackjack(card_list: Sequence[CardLike], from_split: bool = False) -> bool:
    total, _ = hand_value(card_list)
    return not from_split and len(card_list) == 2 and total == 21


def is_rank_bonus_21(card_list: Sequence[CardLike]) -> bool:
    if len(card_list) != 3:
        return False
    rank_set = {card_rank(card) for card in card_list}
    return rank_set == {"6", "7", "8"} or rank_set == {"7"}


def rank_bonus_multiplier(card_list: Sequence[CardLike]) -> float:
    if not is_rank_bonus_21(card_list):
        return 1.0
    suit_list = [card_suit(card) for card in card_list]
    if not all(suit_list) or len(set(suit_list)) != 1:
        return 1.5
    return 3.0 if suit_list[0] == "spades" else 2.0


@cache
def _dealer_tail_distribution(card_tuple: tuple[str, ...], dealer_hits_soft_17: bool) -> tuple[tuple[int, float], ...]:
    total, is_soft = hand_value(card_tuple)
    if total > 21:
        return ((22, 1.0),)
    if total > 17 or (total == 17 and not (is_soft and dealer_hits_soft_17)):
        return ((total, 1.0),)
    outcome_by_total: dict[int, float] = {}
    for rank in RANK_LIST:
        for outcome, probability in _dealer_tail_distribution(tuple(sorted((*card_tuple, rank))), dealer_hits_soft_17):
            outcome_by_total[outcome] = outcome_by_total.get(outcome, 0.0) + probability / len(RANK_LIST)
    return tuple(sorted(outcome_by_total.items()))


@cache
def dealer_outcome_distribution(
    dealer_card: str,
    dealer_hits_soft_17: bool,
    peek_no_blackjack: bool = False,
) -> tuple[tuple[int, float], ...]:
    """Infinite-deck dealer distribution, conditioned on a failed peek when requested."""
    excluded_hole_ranks: set[str] = set()
    if peek_no_blackjack:
        if dealer_card == "A":
            excluded_hole_ranks = {"J", "Q", "K"}
        elif VALUE_BY_RANK[dealer_card] == 10:
            excluded_hole_ranks = {"A"}
    hole_rank_list = [rank for rank in RANK_LIST if rank not in excluded_hole_ranks]
    outcome_by_total: dict[int, float] = {}
    for hole_rank in hole_rank_list:
        if hand_value((dealer_card, hole_rank))[0] == 21:
            outcome_by_total[DEALER_BLACKJACK] = outcome_by_total.get(DEALER_BLACKJACK, 0.0) + 1 / len(hole_rank_list)
            continue
        for outcome, probability in _dealer_tail_distribution(tuple(sorted((dealer_card, hole_rank))), dealer_hits_soft_17):
            outcome_by_total[outcome] = outcome_by_total.get(outcome, 0.0) + probability / len(hole_rank_list)
    return tuple(sorted(outcome_by_total.items()))


def stand_ev(
    card_list: Sequence[CardLike],
    dealer_card: CardLike,
    bet: float,
    doubled: bool,
    config: GameConfig,
    peek_no_blackjack: bool = False,
) -> float:
    return _stand_ev(
        card_list,
        dealer_card,
        bet,
        doubled,
        config.dealer_hits_soft_17,
        config.dealer_blackjack_original_bets_only,
        peek_no_blackjack,
    )


def _stand_ev(
    card_list: Sequence[CardLike],
    dealer_card: CardLike,
    bet: float,
    doubled: bool,
    dealer_hits_soft_17: bool,
    dealer_blackjack_original_bets_only: bool,
    peek_no_blackjack: bool = False,
) -> float:
    player_total, _ = hand_value(card_list)
    if player_total > 21:
        return -bet
    if len(card_list) == 2 and player_total == 21:
        return bet * 1.5
    if player_total == 21:
        win_value = bet
        if not doubled and is_rank_bonus_21(card_list):
            win_value = bet * rank_bonus_multiplier(card_list)
        elif not doubled and len(card_list) >= 5:
            win_value = bet * (3.0 if len(card_list) >= 7 else 2.0 if len(card_list) == 6 else 1.5)
        if peek_no_blackjack or card_rank(dealer_card) not in {"A", "J", "Q", "K"}:
            return win_value
        dealer_blackjack_probability = 3 / 12 if card_rank(dealer_card) == "A" else 1 / 12
        blackjack_loss = -(bet / 2) if doubled and dealer_blackjack_original_bets_only else -bet
        return (1 - dealer_blackjack_probability) * win_value + dealer_blackjack_probability * blackjack_loss

    expected_value = 0.0
    for dealer_total, probability in dealer_outcome_distribution(
        card_rank(dealer_card), dealer_hits_soft_17, peek_no_blackjack
    ):
        if dealer_total == DEALER_BLACKJACK:
            loss = -(bet / 2) if doubled and dealer_blackjack_original_bets_only else -bet
            expected_value += loss * probability
        elif dealer_total > 21 or player_total > dealer_total:
            expected_value += bet * probability
        elif player_total < dealer_total:
            expected_value -= bet * probability
    return expected_value


@cache
def _remove_rank(rank_counts: tuple[int, ...], rank: str) -> tuple[int, ...]:
    index = RANK_INDEX_BY_RANK[rank]
    count = rank_counts[index]
    if count <= 0:
        raise ValueError(f"cannot remove unavailable rank: {rank}")
    next_counts = list(rank_counts)
    next_counts[index] -= 1
    return tuple(next_counts)


@cache
def _rank_probabilities(rank_counts: tuple[int, ...]) -> tuple[tuple[str, float], ...]:
    total = sum(rank_counts)
    if total <= 0:
        return ()
    return tuple(
        (rank, count / total)
        for rank, count in zip(RANK_LIST, rank_counts, strict=True)
        if count > 0
    )


@cache
def _add_rank_total(total: int, soft_aces: int, rank: str) -> tuple[int, int]:
    next_total = total + VALUE_BY_RANK[rank]
    next_soft_aces = soft_aces + (1 if rank == "A" else 0)
    while next_total > 21 and next_soft_aces:
        next_total -= 10
        next_soft_aces -= 1
    return next_total, next_soft_aces


@cache
def _dealer_tail_distribution_finite(
    card_tuple: tuple[str, ...],
    rank_counts: tuple[int, ...],
    dealer_hits_soft_17: bool,
) -> tuple[tuple[int, float], ...]:
    total, is_soft = hand_value(card_tuple)
    return _dealer_tail_distribution_finite_state(total, 1 if is_soft else 0, rank_counts, dealer_hits_soft_17)


@cache
def _dealer_tail_distribution_finite_state(
    total: int,
    soft_aces: int,
    rank_counts: tuple[int, ...],
    dealer_hits_soft_17: bool,
) -> tuple[tuple[int, float], ...]:
    if total > 21:
        return ((22, 1.0),)
    if total > 17 or (total == 17 and not (soft_aces and dealer_hits_soft_17)):
        return ((total, 1.0),)
    outcome_by_total: dict[int, float] = {}
    for rank, probability in _rank_probabilities(rank_counts):
        next_counts = _remove_rank(rank_counts, rank)
        next_total, next_soft_aces = _add_rank_total(total, soft_aces, rank)
        for outcome, tail_probability in _dealer_tail_distribution_finite_state(
            next_total, next_soft_aces, next_counts, dealer_hits_soft_17,
        ):
            outcome_by_total[outcome] = outcome_by_total.get(outcome, 0.0) + probability * tail_probability
    return tuple(sorted(outcome_by_total.items()))


@cache
def dealer_outcome_distribution_finite(
    dealer_card: str,
    rank_counts: tuple[int, ...],
    dealer_hits_soft_17: bool,
    peek_no_blackjack: bool = False,
) -> tuple[tuple[int, float], ...]:
    excluded_hole_ranks: set[str] = set()
    if peek_no_blackjack:
        if dealer_card == "A":
            excluded_hole_ranks = {"J", "Q", "K"}
        elif VALUE_BY_RANK[dealer_card] == 10:
            excluded_hole_ranks = {"A"}
    hole_option_list = [
        (rank, count)
        for rank, count in zip(RANK_LIST, rank_counts, strict=True)
        if count > 0 and rank not in excluded_hole_ranks
    ]
    hole_total = sum(count for _, count in hole_option_list)
    if hole_total <= 0:
        return ((22, 1.0),)

    outcome_by_total: dict[int, float] = {}
    for hole_rank, hole_count in hole_option_list:
        hole_probability = hole_count / hole_total
        next_counts = _remove_rank(rank_counts, hole_rank)
        dealer_cards = tuple(sorted((dealer_card, hole_rank)))
        dealer_total, dealer_soft = hand_value(dealer_cards)
        if dealer_total == 21:
            outcome_by_total[DEALER_BLACKJACK] = outcome_by_total.get(DEALER_BLACKJACK, 0.0) + hole_probability
            continue
        for outcome, tail_probability in _dealer_tail_distribution_finite_state(
            dealer_total, 1 if dealer_soft else 0, next_counts, dealer_hits_soft_17,
        ):
            outcome_by_total[outcome] = outcome_by_total.get(outcome, 0.0) + hole_probability * tail_probability
    return tuple(sorted(outcome_by_total.items()))


def stand_ev_finite(
    card_list: Sequence[CardLike],
    dealer_card: CardLike,
    bet: float,
    doubled: bool,
    config: GameConfig,
    rank_counts: tuple[int, ...],
    peek_no_blackjack: bool = False,
    from_split: bool = False,
) -> float:
    return _stand_ev_finite_core(
        tuple(sorted(card_rank(card) for card in card_list)),
        card_rank(dealer_card),
        bet,
        doubled,
        config.dealer_hits_soft_17,
        config.bonus_after_split,
        config.dealer_blackjack_original_bets_only,
        rank_counts,
        peek_no_blackjack,
        from_split,
    )


@cache
def _stand_ev_finite_core(
    card_tuple: tuple[str, ...],
    dealer_card: str,
    bet: float,
    doubled: bool,
    dealer_hits_soft_17: bool,
    bonus_after_split: bool,
    dealer_blackjack_original_bets_only: bool,
    rank_counts: tuple[int, ...],
    peek_no_blackjack: bool = False,
    from_split: bool = False,
) -> float:
    player_total, _ = hand_value(card_tuple)
    if player_total > 21:
        return -bet
    if is_blackjack(card_tuple, from_split):
        return bet * 1.5
    if player_total == 21:
        win_value = bet
        bonus_allowed = not doubled and (not from_split or bonus_after_split)
        if bonus_allowed and is_rank_bonus_21(card_tuple):
            win_value = bet * rank_bonus_multiplier(card_tuple)
        elif bonus_allowed and len(card_tuple) >= 5:
            win_value = bet * (3.0 if len(card_tuple) >= 7 else 2.0 if len(card_tuple) == 6 else 1.5)
        if peek_no_blackjack or dealer_card not in {"A", "J", "Q", "K"}:
            return win_value

    expected_value = 0.0
    for dealer_total, probability in dealer_outcome_distribution_finite(
        dealer_card, rank_counts, dealer_hits_soft_17, peek_no_blackjack,
    ):
        if dealer_total == DEALER_BLACKJACK:
            loss = -(bet / 2) if doubled and dealer_blackjack_original_bets_only else -bet
            expected_value += loss * probability
        elif player_total == 21 or dealer_total > 21 or player_total > dealer_total:
            expected_value += bet * probability
        elif player_total < dealer_total:
            expected_value -= bet * probability
    return expected_value


@cache
def best_action_for_state_finite(
    card_tuple: tuple[str, ...],
    dealer_card: str,
    bet: float,
    doubled: bool,
    double_count: int,
    can_double: bool,
    can_surrender: bool,
    dealer_hits_soft_17: bool,
    redouble_allowed: bool,
    double_down_rescue: bool,
    initial_surrender_allowed: bool,
    max_double_count: int,
    peek_no_blackjack: bool,
    dealer_blackjack_original_bets_only: bool,
    rank_counts: tuple[int, ...],
    from_split: bool = False,
    bonus_after_split: bool = True,
) -> tuple[str, float]:
    config = GameConfig(
        dealer_hits_soft_17=dealer_hits_soft_17,
        redouble_allowed=redouble_allowed,
        double_down_rescue=double_down_rescue,
        initial_surrender_allowed=initial_surrender_allowed,
        max_double_count=max_double_count,
        dealer_blackjack_original_bets_only=dealer_blackjack_original_bets_only,
        bonus_after_split=bonus_after_split,
    )
    card_list = list(card_tuple)
    total, _ = hand_value(card_list)
    if total >= 21:
        return "stand", stand_ev_finite(
            card_list, dealer_card, bet, doubled, config, rank_counts, peek_no_blackjack, from_split,
        )

    action_value_by_action = {
        "stand": stand_ev_finite(
            card_list, dealer_card, bet, doubled, config, rank_counts, peek_no_blackjack, from_split,
        )
    }
    if can_surrender:
        action_value_by_action["surrender"] = -(bet / 2) if doubled else -bet * 0.5

    if not doubled:
        hit_value = 0.0
        for rank, probability in _rank_probabilities(rank_counts):
            next_counts = _remove_rank(rank_counts, rank)
            _, value = best_action_for_state_finite(
                tuple(sorted((*card_tuple, rank))), dealer_card, bet, False, double_count,
                can_double, False, dealer_hits_soft_17, redouble_allowed,
                double_down_rescue, initial_surrender_allowed, max_double_count, peek_no_blackjack,
                dealer_blackjack_original_bets_only, next_counts, from_split, bonus_after_split,
            )
            hit_value += probability * value
        action_value_by_action["hit"] = hit_value

    may_double = can_double and (
        not doubled or (redouble_allowed and double_count < max_double_count)
    )
    if may_double:
        double_value = 0.0
        for rank, probability in _rank_probabilities(rank_counts):
            next_cards = tuple(sorted((*card_tuple, rank)))
            next_counts = _remove_rank(rank_counts, rank)
            next_bet = bet * 2
            next_count = double_count + 1
            if redouble_allowed and next_count < max_double_count:
                _, value = best_action_for_state_finite(
                    next_cards, dealer_card, next_bet, True, next_count, True,
                    double_down_rescue, dealer_hits_soft_17, redouble_allowed,
                    double_down_rescue, initial_surrender_allowed, max_double_count, peek_no_blackjack,
                    dealer_blackjack_original_bets_only, next_counts, from_split, bonus_after_split,
                )
            else:
                stand_value = stand_ev_finite(list(next_cards), dealer_card, next_bet, True, config,
                                              next_counts, peek_no_blackjack, from_split)
                value = max(stand_value, -(next_bet / 2)) if double_down_rescue and hand_value(next_cards)[0] <= 21 else stand_value
            double_value += probability * value
        action_value_by_action["double"] = double_value

    return max(action_value_by_action.items(), key=lambda item: item[1])


SplitHandState = tuple[tuple[str, ...], float, bool, int, bool]
CompactSplitHandState = tuple[int, int, int, str, float, bool, int, bool]


def _replace_hand(
    hand_tuple: tuple[SplitHandState, ...],
    index: int,
    hand: SplitHandState,
) -> tuple[SplitHandState, ...]:
    hand_list = list(hand_tuple)
    hand_list[index] = hand
    return tuple(hand_list)


def _insert_hand(
    hand_tuple: tuple[SplitHandState, ...],
    index: int,
    hand: SplitHandState,
) -> tuple[SplitHandState, ...]:
    hand_list = list(hand_tuple)
    hand_list.insert(index, hand)
    return tuple(hand_list)


def _compact_one_card(rank: str, bet: float) -> CompactSplitHandState:
    return VALUE_BY_RANK[rank], 1 if rank == "A" else 0, 1, rank, bet, False, 0, False


def _compact_draw(hand: CompactSplitHandState, rank: str) -> CompactSplitHandState:
    total, soft_aces, card_count, split_rank, bet, doubled, double_count, surrendered = hand
    next_total = total + VALUE_BY_RANK[rank]
    next_soft_aces = soft_aces + (1 if rank == "A" else 0)
    while next_total > 21 and next_soft_aces:
        next_total -= 10
        next_soft_aces -= 1
    next_count = card_count + 1
    next_split_rank = ""
    if card_count == 1 and VALUE_BY_RANK[split_rank] == VALUE_BY_RANK[rank]:
        next_split_rank = split_rank
    return next_total, next_soft_aces, next_count, next_split_rank, bet, doubled, double_count, surrendered


@cache
def _stand_compact_split_ev_finite(
    total: int,
    dealer_card: str,
    bet: float,
    doubled: bool,
    dealer_hits_soft_17: bool,
    dealer_blackjack_original_bets_only: bool,
    rank_counts: tuple[int, ...],
    peek_no_blackjack: bool,
) -> float:
    if total > 21:
        return -bet
    if total == 21:
        return bet
    expected_value = 0.0
    for dealer_total, probability in dealer_outcome_distribution_finite(
        dealer_card, rank_counts, dealer_hits_soft_17, peek_no_blackjack,
    ):
        if dealer_total == DEALER_BLACKJACK:
            loss = -(bet / 2) if doubled and dealer_blackjack_original_bets_only else -bet
            expected_value += loss * probability
        elif dealer_total > 21 or total > dealer_total:
            expected_value += bet * probability
        elif total < dealer_total:
            expected_value -= bet * probability
    return expected_value


@cache
def _settle_compact_split_hands_finite(
    finished_hand_tuple: tuple[CompactSplitHandState, ...],
    dealer_card: str,
    dealer_hits_soft_17: bool,
    dealer_blackjack_original_bets_only: bool,
    rank_counts: tuple[int, ...],
    peek_no_blackjack: bool,
) -> float:
    dealer_distribution = dealer_outcome_distribution_finite(
        dealer_card, rank_counts, dealer_hits_soft_17, peek_no_blackjack,
    )
    return _settle_compact_split_hands_with_distribution(
        finished_hand_tuple,
        dealer_distribution,
        dealer_blackjack_original_bets_only,
    )


@cache
def _settle_compact_split_hands_infinite(
    finished_hand_tuple: tuple[CompactSplitHandState, ...],
    dealer_card: str,
    dealer_hits_soft_17: bool,
    dealer_blackjack_original_bets_only: bool,
    peek_no_blackjack: bool,
) -> float:
    dealer_distribution = dealer_outcome_distribution(dealer_card, dealer_hits_soft_17, peek_no_blackjack)
    return _settle_compact_split_hands_with_distribution(
        finished_hand_tuple,
        dealer_distribution,
        dealer_blackjack_original_bets_only,
    )


def _settle_compact_split_hands_with_distribution(
    finished_hand_tuple: tuple[CompactSplitHandState, ...],
    dealer_distribution: tuple[tuple[int, float], ...],
    dealer_blackjack_original_bets_only: bool,
) -> float:
    total_value = 0.0
    for total, _, _, _, bet, doubled, _, surrendered in finished_hand_tuple:
        if surrendered:
            total_value -= bet / 2
            continue
        if total > 21:
            total_value -= bet
            continue
        if total == 21:
            total_value += bet
            continue
        for dealer_total, probability in dealer_distribution:
            if dealer_total == DEALER_BLACKJACK:
                loss = -(bet / 2) if doubled and dealer_blackjack_original_bets_only else -bet
                total_value += loss * probability
            elif dealer_total > 21 or total > dealer_total:
                total_value += bet * probability
            elif total < dealer_total:
                total_value -= bet * probability
    return total_value


def _settle_compact_split_hands(
    finished_hand_tuple: tuple[CompactSplitHandState, ...],
    dealer_card: str,
    dealer_hits_soft_17: bool,
    dealer_blackjack_original_bets_only: bool,
    rank_counts: tuple[int, ...],
    peek_no_blackjack: bool,
    split_dealer_model: str,
) -> float:
    if split_dealer_model == "exact":
        return _settle_compact_split_hands_finite(
            finished_hand_tuple,
            dealer_card,
            dealer_hits_soft_17,
            dealer_blackjack_original_bets_only,
            rank_counts,
            peek_no_blackjack,
        )
    return _settle_compact_split_hands_infinite(
        finished_hand_tuple,
        dealer_card,
        dealer_hits_soft_17,
        dealer_blackjack_original_bets_only,
        peek_no_blackjack,
    )


def _finish_compact_hand(
    finished_hand_tuple: tuple[CompactSplitHandState, ...],
    hand: CompactSplitHandState,
) -> tuple[CompactSplitHandState, ...]:
    return tuple(sorted((*finished_hand_tuple, hand)))


def _pending_compact_hands(*hand_tuple: CompactSplitHandState) -> tuple[CompactSplitHandState, ...]:
    return tuple(sorted(hand_tuple))


@cache
def split_state_ev_finite_no_bonus(
    current_hand: CompactSplitHandState,
    pending_hand_tuple: tuple[CompactSplitHandState, ...],
    finished_hand_tuple: tuple[CompactSplitHandState, ...],
    split_count: int,
    dealer_card: str,
    rank_counts: tuple[int, ...],
    dealer_hits_soft_17: bool,
    redouble_allowed: bool,
    double_down_rescue: bool,
    max_double_count: int,
    max_split_hands: int,
    double_after_split: bool,
    peek_no_blackjack: bool,
    dealer_blackjack_original_bets_only: bool,
    split_dealer_model: str,
) -> float:
    total, _, card_count, split_rank, bet, doubled, double_count, surrendered = current_hand
    if total >= 21 or surrendered:
        next_finished_tuple = _finish_compact_hand(finished_hand_tuple, current_hand)
        if pending_hand_tuple:
            return split_state_ev_finite_no_bonus(
                pending_hand_tuple[0],
                pending_hand_tuple[1:],
                next_finished_tuple,
                split_count,
                dealer_card,
                rank_counts,
                dealer_hits_soft_17,
                redouble_allowed,
                double_down_rescue,
                max_double_count,
                max_split_hands,
                double_after_split,
                peek_no_blackjack,
                dealer_blackjack_original_bets_only,
                split_dealer_model,
            )
        return _settle_compact_split_hands(
            next_finished_tuple,
            dealer_card,
            dealer_hits_soft_17,
            dealer_blackjack_original_bets_only,
            rank_counts,
            peek_no_blackjack,
            split_dealer_model,
        )

    def finish_current(next_hand: CompactSplitHandState) -> float:
        next_finished_tuple = _finish_compact_hand(finished_hand_tuple, next_hand)
        if pending_hand_tuple:
            return split_state_ev_finite_no_bonus(
                pending_hand_tuple[0],
                pending_hand_tuple[1:],
                next_finished_tuple,
                split_count,
                dealer_card,
                rank_counts,
                dealer_hits_soft_17,
                redouble_allowed,
                double_down_rescue,
                max_double_count,
                max_split_hands,
                double_after_split,
                peek_no_blackjack,
                dealer_blackjack_original_bets_only,
                split_dealer_model,
            )
        return _settle_compact_split_hands(
            next_finished_tuple,
            dealer_card,
            dealer_hits_soft_17,
            dealer_blackjack_original_bets_only,
            rank_counts,
            peek_no_blackjack,
            split_dealer_model,
        )

    action_value_by_action: dict[str, float] = {
        "stand": finish_current(current_hand)
    }

    can_surrender = doubled and double_down_rescue and total <= 21
    if can_surrender:
        surrendered_hand = total, current_hand[1], card_count, split_rank, bet, doubled, double_count, True
        action_value_by_action["surrender"] = finish_current(surrendered_hand)

    if not doubled:
        hit_value = 0.0
        for rank, probability in _rank_probabilities(rank_counts):
            next_counts = _remove_rank(rank_counts, rank)
            hit_value += probability * split_state_ev_finite_no_bonus(
                _compact_draw(current_hand, rank),
                pending_hand_tuple,
                finished_hand_tuple,
                split_count,
                dealer_card,
                next_counts,
                dealer_hits_soft_17,
                redouble_allowed,
                double_down_rescue,
                max_double_count,
                max_split_hands,
                double_after_split,
                peek_no_blackjack,
                dealer_blackjack_original_bets_only,
                split_dealer_model,
            )
        action_value_by_action["hit"] = hit_value

    can_double = double_after_split and (not doubled or (redouble_allowed and double_count < max_double_count))
    if can_double:
        double_value = 0.0
        for rank, probability in _rank_probabilities(rank_counts):
            next_counts = _remove_rank(rank_counts, rank)
            drawn = _compact_draw(current_hand, rank)
            next_hand = drawn[0], drawn[1], drawn[2], drawn[3], bet * 2, True, double_count + 1, False
            double_value += probability * split_state_ev_finite_no_bonus(
                next_hand,
                pending_hand_tuple,
                finished_hand_tuple,
                split_count,
                dealer_card,
                next_counts,
                dealer_hits_soft_17,
                redouble_allowed,
                double_down_rescue,
                max_double_count,
                max_split_hands,
                double_after_split,
                peek_no_blackjack,
                dealer_blackjack_original_bets_only,
                split_dealer_model,
            )
        action_value_by_action["double"] = double_value

    can_split = (
        not doubled
        and card_count == 2
        and split_rank
        and split_count < max_split_hands - 1
    )
    if can_split:
        split_value = 0.0
        for rank, probability in _rank_probabilities(rank_counts):
            next_counts = _remove_rank(rank_counts, rank)
            first_hand = _compact_draw(_compact_one_card(split_rank, bet), rank)
            second_hand = _compact_one_card(split_rank, bet)
            split_value += probability * split_state_ev_finite_no_bonus(
                first_hand,
                _pending_compact_hands(second_hand, *pending_hand_tuple),
                finished_hand_tuple,
                split_count + 1,
                dealer_card,
                next_counts,
                dealer_hits_soft_17,
                redouble_allowed,
                double_down_rescue,
                max_double_count,
                max_split_hands,
                double_after_split,
                peek_no_blackjack,
                dealer_blackjack_original_bets_only,
                split_dealer_model,
            )
        action_value_by_action["split"] = split_value

    return max(action_value_by_action.values())


@cache
def split_ev_finite_no_bonus(
    card_tuple: tuple[str, str],
    dealer_card: str,
    bet: float,
    split_count: int,
    config: GameConfig,
    rank_counts: tuple[int, ...],
    peek_no_blackjack: bool,
) -> float:
    first_rank, second_rank = card_tuple
    value = 0.0
    for rank, probability in _rank_probabilities(rank_counts):
        next_counts = _remove_rank(rank_counts, rank)
        first_hand = _compact_draw(_compact_one_card(first_rank, bet), rank)
        second_hand = _compact_one_card(second_rank, bet)
        value += probability * split_state_ev_finite_no_bonus(
            first_hand,
            _pending_compact_hands(second_hand),
            (),
            split_count + 1,
            dealer_card,
            next_counts,
            config.dealer_hits_soft_17,
            config.redouble_allowed,
            config.double_down_rescue,
            config.max_double_count,
            config.max_split_hands,
            config.double_after_split,
            peek_no_blackjack,
            config.dealer_blackjack_original_bets_only,
            config.split_dealer_model,
        )
    return value


@cache
def split_state_ev_finite(
    active_hand_tuple: tuple[SplitHandState, ...],
    hand_index: int,
    finished_hand_tuple: tuple[SplitHandState, ...],
    split_count: int,
    dealer_card: str,
    rank_counts: tuple[int, ...],
    dealer_hits_soft_17: bool,
    redouble_allowed: bool,
    double_down_rescue: bool,
    max_double_count: int,
    max_split_hands: int,
    double_after_split: bool,
    bonus_after_split: bool,
    peek_no_blackjack: bool,
    dealer_blackjack_original_bets_only: bool,
) -> float:
    if hand_index >= len(active_hand_tuple):
        value = 0.0
        for card_tuple, bet, doubled, _, surrendered in finished_hand_tuple:
            if surrendered:
                value -= bet / 2
            else:
                value += _stand_ev_finite_core(
                    card_tuple,
                    dealer_card,
                    bet,
                    doubled,
                    dealer_hits_soft_17,
                    bonus_after_split,
                    dealer_blackjack_original_bets_only,
                    rank_counts,
                    peek_no_blackjack,
                    True,
                )
        return value

    card_tuple, bet, doubled, double_count, surrendered = active_hand_tuple[hand_index]
    if len(card_tuple) == 1:
        value = 0.0
        for rank, probability in _rank_probabilities(rank_counts):
            next_counts = _remove_rank(rank_counts, rank)
            next_hand = (tuple(sorted((*card_tuple, rank))), bet, doubled, double_count, surrendered)
            value += probability * split_state_ev_finite(
                _replace_hand(active_hand_tuple, hand_index, next_hand),
                hand_index,
                finished_hand_tuple,
                split_count,
                dealer_card,
                next_counts,
                dealer_hits_soft_17,
                redouble_allowed,
                double_down_rescue,
                max_double_count,
                max_split_hands,
                double_after_split,
                bonus_after_split,
                peek_no_blackjack,
                dealer_blackjack_original_bets_only,
            )
        return value

    total, _ = hand_value(card_tuple)
    if total >= 21 or surrendered:
        return split_state_ev_finite(
            active_hand_tuple,
            hand_index + 1,
            (*finished_hand_tuple, (card_tuple, bet, doubled, double_count, surrendered)),
            split_count,
            dealer_card,
            rank_counts,
            dealer_hits_soft_17,
            redouble_allowed,
            double_down_rescue,
            max_double_count,
            max_split_hands,
            double_after_split,
            bonus_after_split,
            peek_no_blackjack,
            dealer_blackjack_original_bets_only,
        )

    action_value_by_action: dict[str, float] = {
        "stand": split_state_ev_finite(
            active_hand_tuple,
            hand_index + 1,
            (*finished_hand_tuple, (card_tuple, bet, doubled, double_count, False)),
            split_count,
            dealer_card,
            rank_counts,
            dealer_hits_soft_17,
            redouble_allowed,
            double_down_rescue,
            max_double_count,
            max_split_hands,
            double_after_split,
            bonus_after_split,
            peek_no_blackjack,
            dealer_blackjack_original_bets_only,
        )
    }
    can_surrender = doubled and double_down_rescue and total <= 21
    if can_surrender:
        surrendered_hand = (card_tuple, bet, doubled, double_count, True)
        action_value_by_action["surrender"] = split_state_ev_finite(
            active_hand_tuple,
            hand_index + 1,
            (*finished_hand_tuple, surrendered_hand),
            split_count,
            dealer_card,
            rank_counts,
            dealer_hits_soft_17,
            redouble_allowed,
            double_down_rescue,
            max_double_count,
            max_split_hands,
            double_after_split,
            bonus_after_split,
            peek_no_blackjack,
            dealer_blackjack_original_bets_only,
        )

    if not doubled:
        hit_value = 0.0
        for rank, probability in _rank_probabilities(rank_counts):
            next_counts = _remove_rank(rank_counts, rank)
            next_hand = (tuple(sorted((*card_tuple, rank))), bet, False, double_count, False)
            hit_value += probability * split_state_ev_finite(
                _replace_hand(active_hand_tuple, hand_index, next_hand),
                hand_index,
                finished_hand_tuple,
                split_count,
                dealer_card,
                next_counts,
                dealer_hits_soft_17,
                redouble_allowed,
                double_down_rescue,
                max_double_count,
                max_split_hands,
                double_after_split,
                bonus_after_split,
                peek_no_blackjack,
                dealer_blackjack_original_bets_only,
            )
        action_value_by_action["hit"] = hit_value

    can_double = double_after_split and (not doubled or (redouble_allowed and double_count < max_double_count))
    if can_double:
        double_value = 0.0
        for rank, probability in _rank_probabilities(rank_counts):
            next_counts = _remove_rank(rank_counts, rank)
            next_hand = (tuple(sorted((*card_tuple, rank))), bet * 2, True, double_count + 1, False)
            double_value += probability * split_state_ev_finite(
                _replace_hand(active_hand_tuple, hand_index, next_hand),
                hand_index,
                finished_hand_tuple,
                split_count,
                dealer_card,
                next_counts,
                dealer_hits_soft_17,
                redouble_allowed,
                double_down_rescue,
                max_double_count,
                max_split_hands,
                double_after_split,
                bonus_after_split,
                peek_no_blackjack,
                dealer_blackjack_original_bets_only,
            )
        action_value_by_action["double"] = double_value

    rank_list = list(card_tuple)
    can_split = (
        not doubled
        and len(rank_list) == 2
        and VALUE_BY_RANK[rank_list[0]] == VALUE_BY_RANK[rank_list[1]]
        and split_count < max_split_hands - 1
    )
    if can_split:
        first_rank, second_rank = rank_list
        split_value = 0.0
        for rank, probability in _rank_probabilities(rank_counts):
            next_counts = _remove_rank(rank_counts, rank)
            first_hand = (tuple(sorted((first_rank, rank))), bet, False, 0, False)
            second_hand = ((second_rank,), bet, False, 0, False)
            split_value += probability * split_state_ev_finite(
                _insert_hand(_replace_hand(active_hand_tuple, hand_index, first_hand), hand_index + 1, second_hand),
                hand_index,
                finished_hand_tuple,
                split_count + 1,
                dealer_card,
                next_counts,
                dealer_hits_soft_17,
                redouble_allowed,
                double_down_rescue,
                max_double_count,
                max_split_hands,
                double_after_split,
                bonus_after_split,
                peek_no_blackjack,
                dealer_blackjack_original_bets_only,
            )
        action_value_by_action["split"] = split_value

    return max(action_value_by_action.values())


@cache
def split_ev_finite(
    card_tuple: tuple[str, str],
    dealer_card: str,
    bet: float,
    split_count: int,
    config: GameConfig,
    rank_counts: tuple[int, ...],
    peek_no_blackjack: bool,
) -> float:
    if not config.bonus_after_split:
        return split_ev_finite_no_bonus(card_tuple, dealer_card, bet, split_count, config, rank_counts, peek_no_blackjack)
    first_rank, second_rank = card_tuple
    value = 0.0
    for rank, probability in _rank_probabilities(rank_counts):
        next_counts = _remove_rank(rank_counts, rank)
        first_hand: SplitHandState = (tuple(sorted((first_rank, rank))), bet, False, 0, False)
        second_hand: SplitHandState = ((second_rank,), bet, False, 0, False)
        value += probability * split_state_ev_finite(
            (first_hand, second_hand),
            0,
            (),
            split_count + 1,
            dealer_card,
            next_counts,
            config.dealer_hits_soft_17,
            config.redouble_allowed,
            config.double_down_rescue,
            config.max_double_count,
            config.max_split_hands,
            config.double_after_split,
            config.bonus_after_split,
            peek_no_blackjack,
            config.dealer_blackjack_original_bets_only,
        )
    return value


@cache
def best_action_for_state(
    card_tuple: tuple[str, ...],
    dealer_card: str,
    bet: float,
    doubled: bool,
    double_count: int,
    can_double: bool,
    can_surrender: bool,
    dealer_hits_soft_17: bool,
    redouble_allowed: bool,
    double_down_rescue: bool,
    initial_surrender_allowed: bool,
    max_double_count: int = 3,
    peek_no_blackjack: bool = False,
    dealer_blackjack_original_bets_only: bool = True,
) -> tuple[str, float]:
    card_list = list(card_tuple)
    total, _ = hand_value(card_list)
    if total >= 21:
        return "stand", _stand_ev(
            card_list, dealer_card, bet, doubled,
            dealer_hits_soft_17, dealer_blackjack_original_bets_only, peek_no_blackjack,
        )

    action_value_by_action = {
        "stand": _stand_ev(
            card_list, dealer_card, bet, doubled,
            dealer_hits_soft_17, dealer_blackjack_original_bets_only, peek_no_blackjack,
        )
    }
    if can_surrender:
        if doubled:
            action_value_by_action["surrender"] = -(bet / 2)
        else:
            dealer_blackjack_probability = 0.0
            if not peek_no_blackjack and dealer_card == "A":
                dealer_blackjack_probability = 3 / 12
            elif not peek_no_blackjack and VALUE_BY_RANK[dealer_card] == 10:
                dealer_blackjack_probability = 1 / 12
            # Late surrender loses the full original wager to a dealer blackjack.
            action_value_by_action["surrender"] = -bet * (0.5 + 0.5 * dealer_blackjack_probability)

    # A doubled hand may only stand, rescue, or redouble; it may not take an ordinary hit.
    if not doubled:
        hit_value = 0.0
        for rank in RANK_LIST:
            _, value = best_action_for_state(
                tuple(sorted((*card_tuple, rank))), dealer_card, bet, False, double_count,
                can_double, False, dealer_hits_soft_17, redouble_allowed,
                double_down_rescue, initial_surrender_allowed, max_double_count, peek_no_blackjack,
                dealer_blackjack_original_bets_only,
            )
            hit_value += value / len(RANK_LIST)
        action_value_by_action["hit"] = hit_value

    may_double = can_double and (
        not doubled or (redouble_allowed and double_count < max_double_count)
    )
    if may_double:
        double_value = 0.0
        for rank in RANK_LIST:
            next_cards = tuple(sorted((*card_tuple, rank)))
            next_bet = bet * 2
            next_count = double_count + 1
            if redouble_allowed and next_count < max_double_count:
                _, value = best_action_for_state(
                    next_cards, dealer_card, next_bet, True, next_count, True,
                    double_down_rescue, dealer_hits_soft_17, redouble_allowed,
                    double_down_rescue, initial_surrender_allowed, max_double_count, peek_no_blackjack,
                    dealer_blackjack_original_bets_only,
                )
            else:
                stand_value = _stand_ev(
                    list(next_cards), dealer_card, next_bet, True,
                    dealer_hits_soft_17, dealer_blackjack_original_bets_only, peek_no_blackjack,
                )
                value = max(stand_value, -(next_bet / 2)) if double_down_rescue and hand_value(next_cards)[0] <= 21 else stand_value
            double_value += value / len(RANK_LIST)
        action_value_by_action["double"] = double_value

    return max(action_value_by_action.items(), key=lambda item: item[1])


def make_shoe(config: GameConfig, random_source: random.Random) -> list[Card]:
    card_list = [Card(rank, suit) for _ in range(config.deck_count) for suit in SUIT_LIST for rank in RANK_LIST]
    random_source.shuffle(card_list)
    return card_list


def expose_card(card: CardLike, count_state: dict[str, float], count_system: CountSystem) -> None:
    rank = card_rank(card)
    count_state["running_count"] += count_system.tags[rank] - count_system.tag_offset
    count_state["cards_seen"] += 1
    if count_state.get("track_composition", 0.0):
        count_state[f"seen_{rank}"] = count_state.get(f"seen_{rank}", 0.0) + 1


def draw_card(
    shoe_list: list[Card],
    count_state: dict[str, float],
    count_system: CountSystem,
    visible: bool = True,
) -> Card:
    card = shoe_list.pop()
    count_state["cards_dealt"] += 1
    if visible:
        expose_card(card, count_state, count_system)
    return card


def true_count(count_state: dict[str, float], config: GameConfig) -> int:
    """Running count divided by decks remaining, rounded per ``true_count_rounding``.

    Decks remaining is floored at a quarter deck so a nearly exhausted shoe
    cannot inflate the true count without bound.
    """
    cards_left_in_shoe = config.deck_count * 48 - int(count_state["cards_dealt"])
    decks_left = max(cards_left_in_shoe / 48, 0.25)
    value = count_state["running_count"] / decks_left
    if config.true_count_rounding == "floor":
        return math.floor(value)
    if config.true_count_rounding == "nearest":
        return round(value)
    return math.trunc(value)


def decision_context(count_state: dict[str, float], config: GameConfig) -> DecisionContext:
    total_cards = config.deck_count * 48
    visible_rank_counts = tuple(int(count_state.get(f"seen_{rank}", 0.0)) for rank in RANK_LIST)
    rank_counts = tuple(config.deck_count * 4 - count for count in visible_rank_counts)
    cards_remaining = sum(rank_counts)
    shuffle_at_cards_dealt = int(total_cards * config.penetration)
    cards_until_shuffle = max(shuffle_at_cards_dealt - int(count_state["cards_dealt"]), 0)
    return DecisionContext(
        rank_counts,
        cards_remaining,
        cards_until_shuffle,
        true_count(count_state, config),
        float(count_state["running_count"]),
        float(count_state["cards_dealt"]) / total_cards,
    )


def bet_for_count(candidate: StrategyCandidate, current_true_count: int, config: GameConfig) -> int:
    """Resolve the ramp bet for a true count, clamped to the table limits.

    A resolved bet of zero means Wong out (sit the round); any positive bet is
    clamped into ``[min_bet, max_bet]``.
    """
    bet = config.min_bet
    for threshold, threshold_bet in candidate.bet_by_true_count:
        if current_true_count >= threshold:
            bet = threshold_bet
    if bet == 0:
        return 0
    return min(max(bet, config.min_bet), config.max_bet)


def basic_pair_action(rank_list: list[str], dealer_value: int, can_split: bool) -> str | None:
    if not can_split or len(rank_list) != 2 or VALUE_BY_RANK[rank_list[0]] != VALUE_BY_RANK[rank_list[1]]:
        return None
    pair = rank_list[0]
    # Pair EV depends on the split limit. These defaults keep full-shoe play practical;
    # exact finite split EV is used only when the configured cutoff allows it.
    if pair in {"A", "8"}:
        return "split"
    if pair in {"2", "3", "7"} and dealer_value <= 7:
        return "split"
    if pair == "6" and dealer_value <= 6:
        return "split"
    if pair == "9" and dealer_value in {2, 3, 4, 5, 6, 8, 9}:
        return "split"
    return None


def basic_action(
    card_list: list[CardLike],
    dealer_card: CardLike,
    can_split: bool,
    can_double: bool,
    config: GameConfig,
    peek_no_blackjack: bool = False,
    can_surrender: bool | None = None,
    context: DecisionContext | None = None,
    split_count: int = 0,
    from_split: bool = False,
) -> str:
    rank_list = [card_rank(card) for card in card_list]
    dealer_value = VALUE_BY_RANK[card_rank(dealer_card)]
    can_surrender = len(card_list) == 2 and config.initial_surrender_allowed if can_surrender is None else can_surrender
    legal_action_set = legal_actions(
        can_surrender=can_surrender,
        can_split=can_split,
        can_double=can_double,
        doubled=False,
    )
    if config.basic_strategy_table_path:
        table_action = load_basic_strategy_table(config.basic_strategy_table_path).action_for(
            action_state_list(card_list, dealer_card, can_split, doubled=False),
            legal_action_set,
        )
        if table_action is not None:
            return table_action

    use_finite_ev = (
        context is not None
        and config.strategy_ev_model == "finite"
        and context.cards_remaining <= config.finite_ev_max_cards_remaining
    )
    if use_finite_ev:
        assert context is not None
        action, no_split_value = best_action_for_state_finite(
            tuple(sorted(rank_list)), card_rank(dealer_card), 1.0, False, 0, can_double,
            can_surrender,
            config.dealer_hits_soft_17, config.redouble_allowed, config.double_down_rescue,
            config.initial_surrender_allowed, config.max_double_count, peek_no_blackjack,
            config.dealer_blackjack_original_bets_only, context.rank_counts, from_split, config.bonus_after_split,
        )
        is_pair = len(rank_list) == 2 and VALUE_BY_RANK[rank_list[0]] == VALUE_BY_RANK[rank_list[1]]
        if can_split and is_pair:
            if context.cards_remaining <= config.finite_split_max_cards_remaining:
                split_value = split_ev_finite(
                    (rank_list[0], rank_list[1]),
                    card_rank(dealer_card),
                    1.0,
                    split_count,
                    config,
                    context.rank_counts,
                    peek_no_blackjack,
                )
                if split_value > no_split_value:
                    return "split"
            elif basic_pair_action(rank_list, dealer_value, can_split) == "split":
                return "split"
        return action

    pair_action = basic_pair_action(rank_list, dealer_value, can_split)
    if pair_action is not None:
        return pair_action

    action, _ = best_action_for_state(
        tuple(sorted(rank_list)), card_rank(dealer_card), 1.0, False, 0, can_double,
        can_surrender,
        config.dealer_hits_soft_17, config.redouble_allowed, config.double_down_rescue,
        config.initial_surrender_allowed, config.max_double_count, peek_no_blackjack,
        config.dealer_blackjack_original_bets_only,
    )
    return action


def action_state_list(
    card_list: list[CardLike],
    dealer_card: CardLike,
    can_split: bool,
    doubled: bool,
) -> list[str]:
    total, is_soft = hand_value(card_list)
    dealer_value = VALUE_BY_RANK[card_rank(dealer_card)]
    state_key = f"{'soft' if is_soft else 'hard'}-{total}-vs-{dealer_value}"
    state_list: list[str] = []
    rank_list = [card_rank(card) for card in card_list]
    if can_split and len(rank_list) == 2 and VALUE_BY_RANK[rank_list[0]] == VALUE_BY_RANK[rank_list[1]]:
        state_list.append(f"pair-{rank_list[0]}-vs-{dealer_value}")
    if doubled:
        state_list.append(f"doubled-{state_key}")
    if len(card_list) >= 3:
        state_list.append(f"{len(card_list)}card-{state_key}")
    state_list.append(state_key)
    return state_list


def legal_actions(
    can_surrender: bool,
    can_split: bool,
    can_double: bool,
    doubled: bool,
) -> set[str]:
    legal_action_set = {"stand"}
    if not doubled:
        legal_action_set.add("hit")
    if can_surrender:
        legal_action_set.add("surrender")
    if can_split:
        legal_action_set.add("split")
    if can_double:
        legal_action_set.add("double")
    return legal_action_set


def parse_index_key(key: str) -> tuple[str, str, str]:
    """Split an index key into ``(state, action, direction)``.

    Accepts ``state``, ``state:action``, and ``state:action:direction`` forms;
    an unrecognized direction falls back to ``ge`` so partial keys stay legal.
    """
    part_list = key.rsplit(":", 2)
    if len(part_list) == 1:
        return key, "stand", "ge"
    if len(part_list) == 2:
        state, action = part_list
        return state, action, "ge"
    state, action, direction = part_list
    if direction not in {"ge", "lt"}:
        return key.rsplit(":", 1)[0], key.rsplit(":", 1)[1], "ge"
    return state, action, direction


def indexed_action(
    base_action: str,
    card_list: list[CardLike],
    dealer_card: CardLike,
    current_true_count: int,
    candidate: StrategyCandidate,
    can_surrender: bool,
    can_split: bool,
    can_double: bool,
    doubled: bool,
) -> str:
    state_list = action_state_list(card_list, dealer_card, can_split, doubled)
    legal_action_set = legal_actions(can_surrender, can_split, can_double, doubled)

    for state in state_list:
        matched_rule_list: list[tuple[int, str, str]] = []
        for rule_state, action, direction, threshold in candidate.index_rule_list:
            if rule_state != state or action not in legal_action_set:
                continue
            if doubled and not state.startswith("doubled-") and action in {"double", "surrender"}:
                continue
            matches = current_true_count >= threshold if direction == "ge" else current_true_count < threshold
            if matches:
                matched_rule_list.append((threshold, action, direction))
        if matched_rule_list:
            ge_rules = [rule for rule in matched_rule_list if rule[2] == "ge"]
            lt_rules = [rule for rule in matched_rule_list if rule[2] == "lt"]
            best_rules: list[tuple[int, str, str]] = []
            if ge_rules:
                best_ge_threshold = max(rule[0] for rule in ge_rules)
                best_rules.extend(rule for rule in ge_rules if rule[0] == best_ge_threshold)
            if lt_rules:
                best_lt_threshold = min(rule[0] for rule in lt_rules)
                best_rules.extend(rule for rule in lt_rules if rule[0] == best_lt_threshold)
            action_set = {rule[1] for rule in best_rules}
            if len(action_set) > 1:
                raise ValueError(f"overlapping index actions for {state}: {best_rules}")
            return best_rules[0][1]
        if state.startswith("pair-"):
            return base_action
    return base_action


def action_after_double(
    hand: Hand,
    dealer_card: CardLike,
    config: GameConfig,
    peek_no_blackjack: bool = False,
    context: DecisionContext | None = None,
) -> str:
    can_surrender = config.double_down_rescue and hand_value(hand.card_list)[0] <= 21
    can_double = hand.double_count < config.max_double_count
    if config.basic_strategy_table_path:
        table_action = load_basic_strategy_table(config.basic_strategy_table_path).action_for(
            action_state_list(hand.card_list, dealer_card, can_split=False, doubled=True),
            legal_actions(can_surrender, can_split=False, can_double=can_double, doubled=True),
        )
        if table_action is not None:
            return table_action
    card_tuple = tuple(sorted(card_rank(card) for card in hand.card_list))
    if (
        context is not None
        and config.strategy_ev_model == "finite"
        and context.cards_remaining <= config.finite_ev_max_cards_remaining
    ):
        action, _ = best_action_for_state_finite(
            card_tuple, card_rank(dealer_card), hand.bet, True, hand.double_count, can_double, can_surrender,
            config.dealer_hits_soft_17, config.redouble_allowed, config.double_down_rescue,
            config.initial_surrender_allowed, config.max_double_count, peek_no_blackjack,
            config.dealer_blackjack_original_bets_only, context.rank_counts,
        )
    else:
        action, _ = best_action_for_state(
            card_tuple, card_rank(dealer_card), hand.bet,
            True, hand.double_count, can_double, can_surrender,
            config.dealer_hits_soft_17, config.redouble_allowed, config.double_down_rescue,
            config.initial_surrender_allowed, config.max_double_count, peek_no_blackjack,
            config.dealer_blackjack_original_bets_only,
        )
    return action


def play_hand(
    hand: Hand,
    dealer_card: CardLike,
    shoe_list: list[Card],
    count_state: dict[str, float],
    config: GameConfig,
    count_system: CountSystem,
    candidate: StrategyCandidate | None,
    peek_no_blackjack: bool = False,
    available_bankroll: float | None = None,
    forced_first_action: str | None = None,
) -> list[Hand]:
    hand_list = [hand]
    finished_hand_list: list[Hand] = []
    split_count = 0
    hand_index = 0
    forced_action_pending = forced_first_action is not None
    while hand_index < len(hand_list):
        active_hand = hand_list[hand_index]
        if len(active_hand.card_list) == 1:
            active_hand.card_list.append(draw_card(shoe_list, count_state, count_system))
        while True:
            total, _ = hand_value(active_hand.card_list)
            if total >= 21 or active_hand.surrendered:
                break

            rank_list = [card_rank(card) for card in active_hand.card_list]
            is_pair = len(rank_list) == 2 and VALUE_BY_RANK[rank_list[0]] == VALUE_BY_RANK[rank_list[1]]
            can_split = is_pair and split_count < config.max_split_hands - 1
            can_double = (
                (not active_hand.doubled or config.redouble_allowed)
                and active_hand.double_count < config.max_double_count
                and (not active_hand.from_split or config.double_after_split)
            )
            can_surrender = (
                active_hand.doubled and config.double_down_rescue
                or len(active_hand.card_list) == 2 and config.initial_surrender_allowed and not active_hand.from_split
            )
            committed_wager = sum(wager_at_risk(current_hand) for current_hand in hand_list)
            if available_bankroll is not None:
                can_split = can_split and committed_wager + active_hand.bet <= available_bankroll
                can_double = can_double and committed_wager + active_hand.bet <= available_bankroll
            context = decision_context(count_state, config) if config.strategy_ev_model == "finite" else None
            if active_hand.doubled:
                base_action = action_after_double(active_hand, dealer_card, config, peek_no_blackjack, context)
            else:
                base_action = basic_action(
                    active_hand.card_list, dealer_card, can_split, can_double, config, peek_no_blackjack,
                    can_surrender, context, split_count, active_hand.from_split,
                )
            action = base_action
            if candidate is not None:
                action = indexed_action(
                    base_action, active_hand.card_list, dealer_card,
                    context.true_count if context is not None else true_count(count_state, config),
                    candidate, can_surrender, can_split, can_double, active_hand.doubled,
                )
            if forced_action_pending:
                legal_action_set = {"stand"}
                if not active_hand.doubled:
                    legal_action_set.add("hit")
                if can_surrender:
                    legal_action_set.add("surrender")
                if can_split:
                    legal_action_set.add("split")
                if can_double:
                    legal_action_set.add("double")
                if forced_first_action not in legal_action_set:
                    raise ValueError(f"illegal forced action: {forced_first_action}")
                action = forced_first_action
                forced_action_pending = False

            if action == "surrender" and can_surrender:
                active_hand.surrendered = True
                break
            if action == "split" and can_split:
                first_card, second_card = active_hand.card_list
                split_count += 1
                active_hand.card_list = [first_card, draw_card(shoe_list, count_state, count_system)]
                active_hand.from_split = True
                hand_list.insert(hand_index + 1, Hand([second_card], active_hand.bet, from_split=True))
                continue
            if action == "double" and can_double:
                active_hand.bet *= 2
                active_hand.doubled = True
                active_hand.double_count += 1
                active_hand.card_list.append(draw_card(shoe_list, count_state, count_system))
                continue
            if action == "stand":
                break
            if active_hand.doubled:
                # Illegal indexed hits cannot silently become real post-double hits.
                break
            active_hand.card_list.append(draw_card(shoe_list, count_state, count_system))
        finished_hand_list.append(active_hand)
        hand_index += 1
    return finished_hand_list


def dealer_should_hit(card_list: list[CardLike], config: GameConfig) -> bool:
    total, is_soft = hand_value(card_list)
    return total < 17 or (total == 17 and is_soft and config.dealer_hits_soft_17)


def settle_hand(
    hand: Hand,
    dealer_card_list: list[CardLike],
    config: GameConfig | None = None,
) -> float:
    """Return the player's signed profit for one settled hand versus the dealer.

    Applies naturals, the 5/6/7-card and rank-21 bonuses before falling back to a
    plain total comparison.
    """
    config = config or GameConfig()
    if hand.surrendered:
        return -(hand.bet / 2)
    player_total, _ = hand_value(hand.card_list)
    dealer_total, _ = hand_value(dealer_card_list)
    if player_total > 21:
        return -hand.bet
    if is_blackjack(hand.card_list, hand.from_split):
        return hand.bet * 1.5
    if player_total == 21:
        bonus_allowed = not hand.doubled and (not hand.from_split or config.bonus_after_split)
        if bonus_allowed and is_rank_bonus_21(hand.card_list):
            return hand.bet * rank_bonus_multiplier(hand.card_list)
        if bonus_allowed and len(hand.card_list) >= 5:
            multiplier = 3.0 if len(hand.card_list) >= 7 else 2.0 if len(hand.card_list) == 6 else 1.5
            return hand.bet * multiplier
        return hand.bet
    if dealer_total > 21 or player_total > dealer_total:
        return hand.bet
    if player_total < dealer_total:
        return -hand.bet
    return 0.0


def _can_afford(bankroll: float, bet: int, config: GameConfig) -> bool:
    return not config.enforce_bankroll or bankroll >= bet


def insurance_profit(insurance_bet: float, dealer_blackjack: bool) -> float:
    return insurance_bet * 2 if dealer_blackjack else -insurance_bet


def dealer_blackjack_profit(
    player_hand_list: list[Hand],
    original_bet: float,
    config: GameConfig,
) -> float:
    natural_list = [hand for hand in player_hand_list if is_blackjack(hand.card_list, hand.from_split)]
    if natural_list:
        return sum(hand.bet * 1.5 for hand in natural_list)
    if config.dealer_blackjack_original_bets_only:
        return -original_bet
    return -sum(
        hand.bet / 2 if hand.surrendered and hand.doubled else hand.bet
        for hand in player_hand_list
    )


def fresh_shoe(
    config: GameConfig,
    random_source: random.Random,
    count_system: CountSystem,
) -> tuple[list[Card], dict[str, float]]:
    """Build a shuffled shoe and its zeroed count state, burning hidden cards."""
    shoe_list = make_shoe(config, random_source)
    track_composition = 1.0 if config.strategy_ev_model == "finite" else 0.0
    count_state = {
        "running_count": count_system.initial_running_count,
        "cards_seen": 0.0,
        "cards_dealt": 0.0,
        "track_composition": track_composition,
    }
    if track_composition:
        for rank in RANK_LIST:
            count_state[f"seen_{rank}"] = 0.0
    for _ in range(config.burn_card_count):
        draw_card(shoe_list, count_state, count_system, visible=config.burn_cards_visible)
    return shoe_list, count_state


def simulate_session(
    config: GameConfig,
    count_system: CountSystem,
    candidate: StrategyCandidate,
    rounds: int,
    seed: int,
) -> SessionResult:
    """Play ``rounds`` seeded rounds and return the aggregate ``SessionResult``.

    Fully deterministic in ``seed``: the same arguments always reproduce the same
    bankroll path, so candidates can be compared on common random numbers.
    """
    random_source = random.Random(seed)
    shoe_list, count_state = fresh_shoe(config, random_source, count_system)
    cut_card_position = int(config.deck_count * 48 * (1 - config.penetration))
    bankroll = float(config.starting_bankroll)
    minimum_bankroll = bankroll
    peak_bankroll = bankroll
    maximum_drawdown = 0.0
    ruined = False
    completed_rounds = 0

    for _ in range(rounds):
        if len(shoe_list) <= cut_card_position:
            shoe_list, count_state = fresh_shoe(config, random_source, count_system)

        primary_bet = bet_for_count(candidate, true_count(count_state, config), config)
        if primary_bet == 0:
            # Wonging out still burns a realistic round with the other seats and dealer exposed.
            participating = False
            primary_bet = config.min_bet
        else:
            participating = True
        if participating and not _can_afford(bankroll, primary_bet, config):
            ruined = True
            break

        player_hand_list: list[Hand] = []
        active_player_count = config.player_count if participating else max(0, config.player_count - 1)
        for player_index in range(active_player_count):
            bet = primary_bet if participating and player_index == 0 else config.min_bet
            player_hand_list.append(Hand([draw_card(shoe_list, count_state, count_system)], float(bet)))
        dealer_upcard = draw_card(shoe_list, count_state, count_system)
        for player_hand in player_hand_list:
            player_hand.card_list.append(draw_card(shoe_list, count_state, count_system))
        dealer_hole_card = draw_card(shoe_list, count_state, count_system, visible=False)
        dealer_card_list: list[CardLike] = [dealer_upcard, dealer_hole_card]

        dealer_blackjack = is_blackjack(dealer_card_list)
        insurance_bet = 0.0
        if (
            participating
            and card_rank(dealer_upcard) == "A"
            and candidate.insurance_true_count is not None
            and true_count(count_state, config) >= candidate.insurance_true_count
        ):
            proposed_insurance_bet = primary_bet / 2
            if not config.enforce_bankroll or bankroll >= primary_bet + proposed_insurance_bet:
                insurance_bet = proposed_insurance_bet
        peek_applies = config.dealer_peeks and card_rank(dealer_upcard) in {"A", "J", "Q", "K"}
        peek_no_blackjack = peek_applies and not dealer_blackjack
        finished_by_player_list: list[list[Hand]] = []

        if peek_applies and dealer_blackjack:
            expose_card(dealer_hole_card, count_state, count_system)
            finished_by_player_list = [[hand] for hand in player_hand_list]
        else:
            for player_index, player_hand in enumerate(player_hand_list):
                player_candidate = candidate if player_index == 0 and participating else None
                finished_by_player_list.append(
                    play_hand(
                        player_hand, dealer_upcard, shoe_list, count_state, config, count_system,
                        player_candidate, peek_no_blackjack,
                        bankroll - insurance_bet
                        if player_index == 0 and participating and config.enforce_bankroll
                        else None,
                    )
                )
            expose_card(dealer_hole_card, count_state, count_system)
            while dealer_should_hit(dealer_card_list, config):
                dealer_card_list.append(draw_card(shoe_list, count_state, count_system))

        dealer_blackjack = is_blackjack(dealer_card_list)
        if participating:
            bankroll += insurance_profit(insurance_bet, dealer_blackjack)
            primary_hands = finished_by_player_list[0]
            if dealer_blackjack:
                bankroll += dealer_blackjack_profit(primary_hands, float(primary_bet), config)
            else:
                bankroll += sum(settle_hand(hand, dealer_card_list, config) for hand in primary_hands)

        minimum_bankroll = min(minimum_bankroll, bankroll)
        peak_bankroll = max(peak_bankroll, bankroll)
        maximum_drawdown = max(maximum_drawdown, peak_bankroll - bankroll)

        completed_rounds += 1

    return SessionResult(
        bankroll,
        bankroll - config.starting_bankroll,
        completed_rounds,
        ruined,
        minimum_bankroll,
        maximum_drawdown,
    )
