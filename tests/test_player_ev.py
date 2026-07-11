import unittest

from spanish_21.config import GameConfig
from spanish_21.exact import fresh_rank_counts, remove_rank
from spanish_21.player_ev import exact_no_split_player_ev, exact_no_split_player_grid_ev


class PlayerEvTargetTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
