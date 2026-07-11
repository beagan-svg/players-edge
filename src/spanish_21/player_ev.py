"""Finite-shoe player EV proxies for composition targets."""

from __future__ import annotations

from functools import cache

from spanish_21.config import GameConfig
from spanish_21.exact import RankCounts, draw_probabilities, exact_stand_ev, remove_rank, total_cards
from spanish_21.simulator import RANK_LIST, hand_value

HARD_PLAYER_HANDS_BY_TOTAL = {
    8: (("6", "2"),),
    9: (("7", "2"), ("6", "3")),
    10: (("8", "2"), ("6", "4")),
    11: (("9", "2"), ("6", "5")),
    12: (("K", "2"), ("7", "5")),
    13: (("K", "3"), ("7", "6")),
    14: (("K", "4"), ("8", "6")),
    15: (("K", "5"), ("8", "7")),
    16: (("K", "6"), ("9", "7")),
    17: (("K", "7"), ("9", "8")),
    18: (("K", "8"), ("9", "9")),
    19: (("K", "9"),),
    20: (("K", "Q"),),
}

SOFT_PLAYER_HANDS = (
    ("A", "2"),
    ("A", "3"),
    ("A", "4"),
    ("A", "5"),
    ("A", "6"),
    ("A", "7"),
    ("A", "8"),
    ("A", "9"),
)

MAX_PROXY_CARD_COUNT = 4


def _canonical_cards(cards: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(sorted(cards, key=RANK_LIST.index))


def peek_condition_applies(dealer_upcard: str, config: GameConfig) -> bool:
    return config.dealer_peeks and dealer_upcard in {"A", "J", "Q", "K"}


@cache
def _exact_no_split_player_ev(
    player_cards: tuple[str, ...],
    dealer_upcard: str,
    rank_counts_after_visible_cards: RankCounts,
    config: GameConfig,
    bet: float,
    doubled: bool,
    double_count: int,
    can_surrender: bool = True,
    peek_no_blackjack: bool = False,
) -> float:
    cards = _canonical_cards(player_cards)
    total, _ = hand_value(cards)
    if (
        total >= 21
        or len(cards) >= MAX_PROXY_CARD_COUNT
        or total_cards(rank_counts_after_visible_cards) == 0
    ):
        return exact_stand_ev(
            cards,
            dealer_upcard,
            rank_counts_after_visible_cards,
            bet,
            config,
            peek_no_blackjack,
        )

    best = exact_stand_ev(
        cards,
        dealer_upcard,
        rank_counts_after_visible_cards,
        bet,
        config,
        peek_no_blackjack,
    )
    if can_surrender:
        best = max(best, -(bet / 2))

    if not doubled:
        hit_ev = 0.0
        for rank, probability in draw_probabilities(rank_counts_after_visible_cards):
            next_counts = remove_rank(rank_counts_after_visible_cards, rank)
            hit_ev += probability * _exact_no_split_player_ev(
                _canonical_cards((*cards, rank)),
                dealer_upcard,
                next_counts,
                config,
                bet,
                False,
                double_count,
                False,
                peek_no_blackjack,
            )
        best = max(best, hit_ev)

    may_double = double_count < config.max_double_count and (
        not doubled or config.redouble_allowed
    )
    if may_double:
        double_ev = 0.0
        for rank, probability in draw_probabilities(rank_counts_after_visible_cards):
            next_counts = remove_rank(rank_counts_after_visible_cards, rank)
            double_ev += probability * _exact_no_split_player_ev(
                _canonical_cards((*cards, rank)),
                dealer_upcard,
                next_counts,
                config,
                bet * 2,
                True,
                double_count + 1,
                config.double_down_rescue,
                peek_no_blackjack,
            )
        best = max(best, double_ev)

    return best


def exact_no_split_player_ev(
    player_cards: tuple[str, ...],
    dealer_upcard: str,
    rank_counts_after_visible_cards: RankCounts,
    config: GameConfig,
    can_double: bool = True,
    can_surrender: bool = True,
    peek_no_blackjack: bool = False,
) -> float:
    """Best finite-shoe EV for hit/stand/double/redouble/rescue, excluding splits.

    This target includes redouble and double-down rescue when configured. It
    still excludes splits; split support must be added as a sequential multi-hand
    solver, not as an independent-hand approximation. To keep composition
    generation tractable, hit recursion is bounded and hands stand once they
    reach ``MAX_PROXY_CARD_COUNT`` cards.
    """
    if can_double:
        double_count = 0
    else:
        double_count = config.max_double_count
    return _exact_no_split_player_ev(
        player_cards,
        dealer_upcard,
        rank_counts_after_visible_cards,
        config,
        1.0,
        False,
        double_count,
        can_surrender and config.initial_surrender_allowed and len(player_cards) == 2,
        peek_no_blackjack,
    )


def exact_no_split_player_grid_ev(config: GameConfig, rank_counts: RankCounts) -> float:
    """Average bounded no-split/redouble player EV over stable two-card/upcard states."""
    ev_list = []
    for player_cards in (*SOFT_PLAYER_HANDS, *(hand for hands in HARD_PLAYER_HANDS_BY_TOTAL.values() for hand in hands)):
        for dealer_upcard in RANK_LIST:
            counts = rank_counts
            try:
                for rank in (*player_cards, dealer_upcard):
                    counts = remove_rank(counts, rank)
            except ValueError:
                continue
            ev_list.append(
                exact_no_split_player_ev(
                    _canonical_cards(player_cards),
                    dealer_upcard,
                    counts,
                    config,
                    can_double=True,
                    can_surrender=config.initial_surrender_allowed,
                    peek_no_blackjack=peek_condition_applies(dealer_upcard, config),
                )
            )
    if not ev_list:
        raise ValueError("player EV grid produced no states")
    return sum(ev_list) / len(ev_list)
