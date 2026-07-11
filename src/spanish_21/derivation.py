"""Count-tag derivation from exact finite-shoe EV signals.

This is the bridge between the exact layer and the simulator. The first signal
implemented here is deliberately narrow: exact standing EV over a stable grid of
hard totals and dealer upcards. It is not the final full-game EV signal, but it
is finite-shoe, reproducible, and derived from computed EV rather than manual
count tables.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

from spanish_21.config import CountSystem, GameConfig
from spanish_21.exact import exact_stand_ev, fresh_rank_counts, remove_rank
from spanish_21.simulator import RANK_LIST

HARD_STAND_HANDS_BY_TOTAL = {
    12: (("K", "2"), ("9", "3"), ("7", "5")),
    13: (("K", "3"), ("9", "4"), ("7", "6")),
    14: (("K", "4"), ("9", "5"), ("8", "6")),
    15: (("K", "5"), ("9", "6"), ("8", "7")),
    16: (("K", "6"), ("9", "7"), ("8", "8")),
    17: (("K", "7"), ("9", "8")),
    18: (("K", "8"), ("9", "9")),
    19: (("K", "9"), ("Q", "9")),
    20: (("K", "Q"), ("J", "Q")),
}


@dataclass(frozen=True)
class DerivedCount:
    method: str
    eor_by_rank: dict[str, float]
    tags: dict[str, int]
    initial_running_count: int
    normalization: str

    def as_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "eor_by_rank": self.eor_by_rank,
            "tags": self.tags,
            "initial_running_count": self.initial_running_count,
            "normalization": self.normalization,
        }


def _remove_visible_cards(rank_counts: tuple[int, ...], cards: tuple[str, ...]) -> tuple[int, ...]:
    next_counts = rank_counts
    for rank in cards:
        next_counts = remove_rank(next_counts, rank)
    return next_counts


@cache
def exact_standing_grid_ev(config: GameConfig, base_counts: tuple[int, ...]) -> float:
    """Average exact stand EV over a fixed hard-total/upcard grid."""
    ev_list = []
    for hand_list in HARD_STAND_HANDS_BY_TOTAL.values():
        for player_cards in hand_list:
            for dealer_upcard in RANK_LIST:
                visible_cards = (*player_cards, dealer_upcard)
                try:
                    counts = _remove_visible_cards(base_counts, visible_cards)
                except ValueError:
                    continue
                ev_list.append(
                    exact_stand_ev(
                        player_cards,
                        dealer_upcard,
                        counts,
                        1.0,
                        config,
                        peek_no_blackjack=config.dealer_peeks
                        and dealer_upcard in {"A", "J", "Q", "K"},
                    )
                )
    if not ev_list:
        raise ValueError("standing EV grid produced no states")
    return sum(ev_list) / len(ev_list)


def exact_standing_eor(config: GameConfig) -> dict[str, float]:
    """Return exact finite-shoe standing-EV EOR by rank.

    Positive EOR means removing that rank improves the player's average EV over
    the standing grid.
    """
    full_counts = fresh_rank_counts(config.deck_count)
    full_ev = exact_standing_grid_ev(config, full_counts)
    eor_by_rank = {}
    for rank in RANK_LIST:
        removed_counts = remove_rank(full_counts, rank)
        eor_by_rank[rank] = exact_standing_grid_ev(config, removed_counts) - full_ev
    return eor_by_rank


def integer_tags_from_eor(eor_by_rank: dict[str, float], max_level: int = 3) -> dict[str, int]:
    """Map EOR values to practical integer tags with high count = better shoe."""
    if max_level < 1:
        raise ValueError("max_level must be positive")
    values = [eor_by_rank[rank] for rank in RANK_LIST]
    centered = [value - sum(values) / len(values) for value in values]
    max_abs = max(abs(value) for value in centered)
    if max_abs == 0:
        return dict.fromkeys(RANK_LIST, 0)
    raw_tags = [round(value / max_abs * max_level) for value in centered]
    nonzero = [abs(tag) for tag in raw_tags if tag]
    if nonzero:
        divisor = nonzero[0]
        for tag in nonzero[1:]:
            divisor = math.gcd(divisor, tag)
        raw_tags = [tag // divisor for tag in raw_tags]
    return {rank: int(tag) for rank, tag in zip(RANK_LIST, raw_tags, strict=True)}


def derive_count_from_exact_standing_eor(config: GameConfig, max_level: int = 3) -> DerivedCount:
    eor_by_rank = exact_standing_eor(config)
    tags = integer_tags_from_eor(eor_by_rank, max_level)
    initial_running_count = -sum(tags[rank] * config.deck_count * 4 for rank in RANK_LIST)
    return DerivedCount(
        method="EXACT_FINITE_SHOE_STANDING_EOR_PROXY",
        eor_by_rank=eor_by_rank,
        tags=tags,
        initial_running_count=initial_running_count,
        normalization="true_count = running_count / decks_remaining",
    )


def derived_count_system(config: GameConfig, max_level: int = 3) -> CountSystem:
    derived = derive_count_from_exact_standing_eor(config, max_level)
    return CountSystem("exact-standing-eor-derived", derived.tags)
