import unittest

from spanish_21.config import GameConfig
from spanish_21.exact import fresh_rank_counts, remove_rank
from spanish_21.player_ev import (
    exact_no_split_player_ev,
    exact_no_split_player_grid_ev,
    exact_split_aware_player_ev,
)
from spanish_21.simulator import RANK_LIST


class PlayerEvTargetTest(unittest.TestCase):
    def tiny_split_counts(self) -> tuple[int, ...]:
        counts = [0] * len(RANK_LIST)
        for rank, count in (("K", 4), ("A", 1), ("2", 1)):
            counts[RANK_LIST.index(rank)] = count
        return tuple(counts)

    def test_twenty_is_better_than_stiff_hand(self) -> None:
        config = GameConfig(deck_count=1)
        counts = fresh_rank_counts(1)
        for rank in ("K", "Q", "6"):
            counts = remove_rank(counts, rank)
        strong = exact_no_split_player_ev(("K", "Q"), "6", counts, config)

        counts = fresh_rank_counts(1)
        for rank in ("K", "6", "6"):
            counts = remove_rank(counts, rank)
        weak = exact_no_split_player_ev(("K", "6"), "6", counts, config)
        self.assertGreater(strong, weak)

    def test_grid_ev_is_deterministic(self) -> None:
        config = GameConfig(deck_count=1)
        counts = fresh_rank_counts(1)
        self.assertEqual(
            exact_no_split_player_grid_ev(config, counts),
            exact_no_split_player_grid_ev(config, counts),
        )

    def test_double_limits_are_respected(self) -> None:
        config = GameConfig(deck_count=1)
        limited = GameConfig(deck_count=1, redouble_allowed=False, max_double_count=1)
        counts = fresh_rank_counts(1)
        for rank in ("6", "5", "6"):
            counts = remove_rank(counts, rank)
        allowed_value = exact_no_split_player_ev(("6", "5"), "6", counts, config)
        limited_value = exact_no_split_player_ev(("6", "5"), "6", counts, limited)
        self.assertGreaterEqual(allowed_value, limited_value)

    def test_split_aware_value_includes_split_option(self) -> None:
        config = GameConfig(deck_count=1, max_split_hands=2, max_double_count=1, redouble_allowed=False)
        counts = self.tiny_split_counts()
        split_aware = exact_split_aware_player_ev(("8", "8"), "6", counts, config)
        no_split = exact_no_split_player_ev(("8", "8"), "6", counts, config)
        self.assertGreaterEqual(split_aware, no_split)

    def test_split_limit_disables_split_option(self) -> None:
        config = GameConfig(deck_count=1, max_split_hands=1, max_double_count=1, redouble_allowed=False)
        counts = self.tiny_split_counts()
        self.assertEqual(
            exact_split_aware_player_ev(("8", "8"), "6", counts, config),
            exact_no_split_player_ev(("8", "8"), "6", counts, config),
        )

    def test_redouble_after_split_flag_is_respected(self) -> None:
        allowed = GameConfig(deck_count=1, max_split_hands=2, max_double_count=2, redouble_allowed=True)
        blocked = GameConfig(
            deck_count=1,
            max_split_hands=2,
            max_double_count=2,
            redouble_allowed=True,
            redouble_after_split=False,
        )
        counts = self.tiny_split_counts()
        self.assertGreaterEqual(
            exact_split_aware_player_ev(("8", "8"), "6", counts, allowed),
            exact_split_aware_player_ev(("8", "8"), "6", counts, blocked),
        )

    def test_split_aware_value_is_deterministic(self) -> None:
        config = GameConfig(deck_count=1, max_split_hands=2, max_double_count=1, redouble_allowed=False)
        counts = self.tiny_split_counts()
        self.assertEqual(
            exact_split_aware_player_ev(("8", "8"), "6", counts, config),
            exact_split_aware_player_ev(("8", "8"), "6", counts, config),
        )


if __name__ == "__main__":
    unittest.main()
