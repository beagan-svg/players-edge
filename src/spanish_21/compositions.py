"""Reachable shoe compositions and EV targets for count optimization."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

from spanish_21.config import GameConfig
from spanish_21.derivation import exact_standing_grid_ev
from spanish_21.exact import RankCounts, fresh_rank_counts, remove_rank, total_cards
from spanish_21.player_ev import exact_no_split_player_grid_ev, exact_split_aware_player_grid_ev
from spanish_21.simulator import RANK_LIST

CompositionEvTarget = Literal[
    "standing-grid",
    "bounded-no-split-redouble-player",
    "bounded-split-redouble-player",
]


@dataclass(frozen=True)
class CompositionTarget:
    rank_counts: RankCounts
    cards_dealt: int
    ev: float

    @property
    def cards_remaining(self) -> int:
        return total_cards(self.rank_counts)

    def removed_counts(self, deck_count: int) -> tuple[int, ...]:
        full_count = deck_count * 4
        return tuple(full_count - count for count in self.rank_counts)

    def as_dict(self) -> dict[str, object]:
        return {
            "cards_dealt": self.cards_dealt,
            "cards_remaining": self.cards_remaining,
            "ev": self.ev,
            "rank_counts": dict(zip(RANK_LIST, self.rank_counts, strict=True)),
        }


def composition_ev(config: GameConfig, rank_counts: RankCounts, ev_target: CompositionEvTarget) -> float:
    if ev_target == "standing-grid":
        return exact_standing_grid_ev(config, rank_counts)
    if ev_target == "bounded-no-split-redouble-player":
        return exact_no_split_player_grid_ev(config, rank_counts)
    if ev_target == "bounded-split-redouble-player":
        return exact_split_aware_player_grid_ev(config, rank_counts)
    raise ValueError(f"unknown composition EV target: {ev_target}")


def shuffled_rank_shoe(config: GameConfig, random_source: random.Random) -> list[str]:
    rank_list = [rank for rank in RANK_LIST for _ in range(config.deck_count * 4)]
    random_source.shuffle(rank_list)
    return rank_list


def composition_after_dealing(config: GameConfig, dealt_ranks: tuple[str, ...]) -> RankCounts:
    rank_counts = fresh_rank_counts(config.deck_count)
    for rank in dealt_ranks:
        rank_counts = remove_rank(rank_counts, rank)
    return rank_counts


def reachable_composition_targets(
    config: GameConfig,
    sample_count: int,
    seed: int,
    ev_target: CompositionEvTarget = "standing-grid",
) -> tuple[CompositionTarget, ...]:
    """Generate deterministic reachable compositions and EV estimates."""
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    random_source = random.Random(seed)
    max_cards_dealt = int(config.deck_count * 48 * config.penetration)
    full_counts = fresh_rank_counts(config.deck_count)
    targets = [
        CompositionTarget(
            full_counts,
            0,
            composition_ev(config, full_counts, ev_target),
        )
    ]
    for _ in range(sample_count - 1):
        shoe = shuffled_rank_shoe(config, random_source)
        cards_dealt = random_source.randint(1, max_cards_dealt)
        rank_counts = composition_after_dealing(config, tuple(shoe[:cards_dealt]))
        targets.append(
            CompositionTarget(
                rank_counts,
                cards_dealt,
                composition_ev(config, rank_counts, ev_target),
            )
        )
    return tuple(targets)
