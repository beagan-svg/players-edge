"""Configuration objects and named count tag tables."""

from __future__ import annotations

from dataclasses import dataclass, field

STARTING_COUNT_TAGS = {
    "A": -2,
    "K": -1,
    "Q": -1,
    "J": -1,
    "9": 0,
    "8": 0,
    "7": 0,
    "6": 1,
    "5": 1,
    "4": 1,
    "3": 1,
    "2": 1,
}

HI_LO_COUNT_TAGS = {
    "A": -1,
    "K": -1,
    "Q": -1,
    "J": -1,
    "9": 0,
    "8": 0,
    "7": 0,
    "6": 1,
    "5": 1,
    "4": 1,
    "3": 1,
    "2": 1,
}

ACE_NEUTRAL_COUNT_TAGS = {
    "A": 0,
    "K": -1,
    "Q": -1,
    "J": -1,
    "9": 0,
    "8": 0,
    "7": 0,
    "6": 1,
    "5": 1,
    "4": 1,
    "3": 1,
    "2": 1,
}

INVERSE_STARTING_COUNT_TAGS = {rank: -tag for rank, tag in STARTING_COUNT_TAGS.items()}

ACE_HEAVY_COUNT_TAGS = {
    "A": -3,
    "K": -1,
    "Q": -1,
    "J": -1,
    "9": 0,
    "8": 0,
    "7": 0,
    "6": 1,
    "5": 1,
    "4": 1,
    "3": 1,
    "2": 2,
}

LOW_CARD_HEAVY_COUNT_TAGS = {
    "A": -2,
    "K": -1,
    "Q": -1,
    "J": -1,
    "9": 0,
    "8": 0,
    "7": 0,
    "6": 1,
    "5": 2,
    "4": 2,
    "3": 1,
    "2": 1,
}


@dataclass(frozen=True)
class GameConfig:
    deck_count: int = 5
    player_count: int = 3
    starting_bankroll: float = 500.0
    min_bet: int = 5
    max_bet: int = 20
    dealer_hits_soft_17: bool = True
    dealer_peeks: bool = True
    double_after_split: bool = True
    redouble_allowed: bool = True
    double_down_rescue: bool = True
    initial_surrender_allowed: bool = True
    penetration: float = 0.75
    max_split_hands: int = 4
    max_double_count: int = 3
    bonus_after_split: bool = True
    dealer_blackjack_original_bets_only: bool = True
    enforce_bankroll: bool = False
    burn_card_count: int = 1
    burn_cards_visible: bool = False
    true_count_rounding: str = "floor"
    basic_strategy_table_path: str | None = None
    strategy_ev_model: str = "infinite"
    finite_ev_max_cards_remaining: int = 96
    split_dealer_model: str = "exact"
    finite_split_max_cards_remaining: int = 96

    def __post_init__(self) -> None:
        if self.deck_count < 1 or self.player_count < 1:
            raise ValueError("deck_count and player_count must be positive")
        if not 0 < self.penetration < 1:
            raise ValueError("penetration must be between 0 and 1")
        if self.min_bet <= 0 or self.max_bet < self.min_bet:
            raise ValueError("bet limits must be positive and max_bet must be at least min_bet")
        if self.starting_bankroll < 0:
            raise ValueError("starting_bankroll cannot be negative")
        if self.max_split_hands < 1 or self.max_double_count < 1:
            raise ValueError("split and double limits must be positive")
        if not 0 <= self.burn_card_count < self.deck_count * 48:
            raise ValueError("burn_card_count is outside the shoe")
        if self.true_count_rounding not in {"floor", "truncate", "nearest"}:
            raise ValueError("true_count_rounding must be floor, truncate, or nearest")
        if self.basic_strategy_table_path is not None and not self.basic_strategy_table_path:
            raise ValueError("basic_strategy_table_path cannot be empty")
        if self.strategy_ev_model not in {"infinite", "finite"}:
            raise ValueError("strategy_ev_model must be infinite or finite")
        if self.finite_ev_max_cards_remaining < 0:
            raise ValueError("finite_ev_max_cards_remaining cannot be negative")
        if self.split_dealer_model not in {"exact", "infinite"}:
            raise ValueError("split_dealer_model must be exact or infinite")
        if self.finite_split_max_cards_remaining < 0:
            raise ValueError("finite_split_max_cards_remaining cannot be negative")


@dataclass(frozen=True)
class CountSystem:
    name: str = "starting-count"
    tags: dict[str, int] = field(default_factory=lambda: STARTING_COUNT_TAGS)
    tag_offset_mode: str = "centered"
    initial_running_count: float = 0.0
    _tag_offset: float = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if set(self.tags) != set(STARTING_COUNT_TAGS):
            raise ValueError("count tags must define every Spanish-deck rank exactly once")
        if not self.name:
            raise ValueError("count system name cannot be empty")
        if any(type(tag) is not int for tag in self.tags.values()):
            raise ValueError("count tags must be integers")
        if self.tag_offset_mode not in {"centered", "raw"}:
            raise ValueError("tag_offset_mode must be centered or raw")
        object.__setattr__(self, "tags", dict(self.tags))
        offset = 0.0 if self.tag_offset_mode == "raw" else sum(self.tags.values()) / len(self.tags)
        object.__setattr__(self, "_tag_offset", offset)

    @property
    def tag_offset(self) -> float:
        """Expected tag per exposed card; centering supports balanced and unbalanced counts."""
        return self._tag_offset


@dataclass(frozen=True)
class SearchConfig:
    rounds: int = 10_000
    sessions_per_candidate: int = 12
    worker_count: int = 4
    seed: int = 21
    final_rounds: int = 100_000
    finalist_count: int = 12

    def __post_init__(self) -> None:
        if self.rounds < 1 or self.final_rounds < 1:
            raise ValueError("round counts must be positive")
        if self.sessions_per_candidate < 1:
            raise ValueError("sessions_per_candidate must be positive")
        if self.worker_count < 1:
            raise ValueError("worker_count must be positive")
        if self.finalist_count < 1:
            raise ValueError("finalist_count must be positive")
