"""Reachable shoe compositions and EV targets for count optimization."""

from __future__ import annotations

import random
from dataclasses import dataclass

from spanish_21.config import GameConfig
from spanish_21.derivation import exact_standing_grid_ev
from spanish_21.exact import RankCounts, fresh_rank_counts, remove_rank, total_cards
from spanish_21.simulator import RANK_LIST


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
) -> tuple[CompositionTarget, ...]:
    """Generate deterministic reachable compositions and exact standing-grid EVs."""
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    random_source = random.Random(seed)
    max_cards_dealt = int(config.deck_count * 48 * config.penetration)
    targets = [
        CompositionTarget(
            fresh_rank_counts(config.deck_count),
            0,
            exact_standing_grid_ev(config, fresh_rank_counts(config.deck_count)),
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
                exact_standing_grid_ev(config, rank_counts),
            )
        )
    return tuple(targets)

