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
SplitHandState = tuple[tuple[str, ...], float, bool, int]
CompletedSplitHand = tuple[tuple[str, ...], float]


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
    from_split: bool = False,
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
            from_split,
            not from_split or config.bonus_after_split,
        )

    best = exact_stand_ev(
        cards,
        dealer_upcard,
        rank_counts_after_visible_cards,
        bet,
        config,
        peek_no_blackjack,
        from_split,
        not from_split or config.bonus_after_split,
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
                from_split,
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
                from_split,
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
    from_split: bool = False,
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
        from_split,
    )


def _can_split(cards: tuple[str, ...], split_hand_count: int, config: GameConfig) -> bool:
    return (
        len(cards) == 2
        and cards[0] == cards[1]
        and split_hand_count < config.max_split_hands
    )


def _split_hand_state(
    cards: tuple[str, ...],
    bet: float = 1.0,
    doubled: bool = False,
    double_count: int = 0,
) -> SplitHandState:
    return (_canonical_cards(cards), bet, doubled, double_count)


@cache
def _completed_split_hand_ev(
    completed_hands: tuple[CompletedSplitHand, ...],
    dealer_upcard: str,
    rank_counts: RankCounts,
    config: GameConfig,
    peek_no_blackjack: bool,
) -> float:
    return sum(
        exact_stand_ev(
            cards,
            dealer_upcard,
            rank_counts,
            bet,
            config,
            peek_no_blackjack,
            from_split=True,
            bonus_allowed=config.bonus_after_split,
        )
        for cards, bet in completed_hands
    )


@cache
def _exact_split_multi_hand_ev(
    active_hands: tuple[SplitHandState, ...],
    completed_hands: tuple[CompletedSplitHand, ...],
    dealer_upcard: str,
    rank_counts: RankCounts,
    config: GameConfig,
    split_hand_count: int,
    peek_no_blackjack: bool,
) -> float:
    if not active_hands:
        return _completed_split_hand_ev(
            completed_hands,
            dealer_upcard,
            rank_counts,
            config,
            peek_no_blackjack,
        )

    active_cards, bet, doubled, double_count = active_hands[0]
    active_cards = _canonical_cards(active_cards)
    rest = active_hands[1:]

    if len(active_cards) == 1:
        ev = 0.0
        for rank, probability in draw_probabilities(rank_counts):
            next_counts = remove_rank(rank_counts, rank)
            ev += probability * _exact_split_multi_hand_ev(
                (_split_hand_state((*active_cards, rank), bet, doubled, double_count), *rest),
                completed_hands,
                dealer_upcard,
                next_counts,
                config,
                split_hand_count,
                peek_no_blackjack,
            )
        return ev
    total, _ = hand_value(active_cards)
    next_completed = (*completed_hands, (active_cards, bet))
    if total >= 21 or len(active_cards) >= MAX_PROXY_CARD_COUNT or total_cards(rank_counts) == 0:
        return _exact_split_multi_hand_ev(
            rest,
            next_completed,
            dealer_upcard,
            rank_counts,
            config,
            split_hand_count,
            peek_no_blackjack,
        )

    best = _exact_split_multi_hand_ev(
        rest,
        next_completed,
        dealer_upcard,
        rank_counts,
        config,
        split_hand_count,
        peek_no_blackjack,
    )

    if doubled and config.double_down_rescue:
        rescue_value = -(bet / 2) + _exact_split_multi_hand_ev(
            rest,
            completed_hands,
            dealer_upcard,
            rank_counts,
            config,
            split_hand_count,
            peek_no_blackjack,
        )
        best = max(best, rescue_value)

    if not doubled:
        hit_ev = 0.0
        for rank, probability in draw_probabilities(rank_counts):
            next_counts = remove_rank(rank_counts, rank)
            hit_ev += probability * _exact_split_multi_hand_ev(
                (_split_hand_state((*active_cards, rank), bet, False, double_count), *rest),
                completed_hands,
                dealer_upcard,
                next_counts,
                config,
                split_hand_count,
                peek_no_blackjack,
            )
        best = max(best, hit_ev)

    may_double = config.double_after_split and double_count < config.max_double_count and (
        not doubled or (config.redouble_allowed and config.redouble_after_split)
    )
    if may_double:
        double_ev = 0.0
        for rank, probability in draw_probabilities(rank_counts):
            next_counts = remove_rank(rank_counts, rank)
            double_ev += probability * _exact_split_multi_hand_ev(
                (_split_hand_state((*active_cards, rank), bet * 2, True, double_count + 1), *rest),
                completed_hands,
                dealer_upcard,
                next_counts,
                config,
                split_hand_count,
                peek_no_blackjack,
            )
        best = max(best, double_ev)

    if not _can_split(active_cards, split_hand_count, config):
        return best

    split_value = _exact_split_multi_hand_ev(
        (
            _split_hand_state((active_cards[0],)),
            _split_hand_state((active_cards[1],)),
            *rest,
        ),
        completed_hands,
        dealer_upcard,
        rank_counts,
        config,
        split_hand_count + 1,
        peek_no_blackjack,
    )
    return max(best, split_value)


def exact_split_aware_player_ev(
    player_cards: tuple[str, ...],
    dealer_upcard: str,
    rank_counts_after_visible_cards: RankCounts,
    config: GameConfig,
    peek_no_blackjack: bool = False,
) -> float:
    """Best bounded finite-shoe EV including sequential shared-shoe splits."""
    cards = _canonical_cards(player_cards)
    play_value = exact_no_split_player_ev(
        cards,
        dealer_upcard,
        rank_counts_after_visible_cards,
        config,
        can_double=True,
        can_surrender=config.initial_surrender_allowed,
        peek_no_blackjack=peek_no_blackjack,
    )
    if not _can_split(cards, 1, config):
        return play_value
    split_value = _exact_split_multi_hand_ev(
        (_split_hand_state((cards[0],)), _split_hand_state((cards[1],))),
        (),
        dealer_upcard,
        rank_counts_after_visible_cards,
        config,
        2,
        peek_no_blackjack,
    )
    return max(play_value, split_value)


@cache
def exact_no_split_player_grid_ev(config: GameConfig, rank_counts: RankCounts) -> float:
    """Average bounded no-split/redouble player EV over stable two-card/upcard states."""
    return _player_grid_ev(config, rank_counts, split_aware=False)


@cache
def exact_split_aware_player_grid_ev(config: GameConfig, rank_counts: RankCounts) -> float:
    """Average bounded split/redouble player EV over stable two-card/upcard states."""
    return _player_grid_ev(config, rank_counts, split_aware=True)


def _player_grid_ev(config: GameConfig, rank_counts: RankCounts, split_aware: bool) -> float:
    ev_list = []
    player_hand_list = [
        *SOFT_PLAYER_HANDS,
        *(hand for hands in HARD_PLAYER_HANDS_BY_TOTAL.values() for hand in hands),
    ]
    if split_aware:
        player_hand_list.extend((rank, rank) for rank in RANK_LIST)
    for player_cards in player_hand_list:
        for dealer_upcard in RANK_LIST:
            counts = rank_counts
            try:
                for rank in (*player_cards, dealer_upcard):
                    counts = remove_rank(counts, rank)
            except ValueError:
                continue
            is_pair = len(player_cards) == 2 and player_cards[0] == player_cards[1]
            ev_function = exact_split_aware_player_ev if split_aware and is_pair else exact_no_split_player_ev
            ev_list.append(
                ev_function(
                    _canonical_cards(player_cards),
                    dealer_upcard,
                    counts,
                    config,
                    peek_no_blackjack=peek_condition_applies(dealer_upcard, config),
                )
            )
    if not ev_list:
        raise ValueError("player EV grid produced no states")
    return sum(ev_list) / len(ev_list)
