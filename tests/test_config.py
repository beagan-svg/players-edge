import unittest

from spanish_21.config import STARTING_COUNT_TAGS, CountSystem, GameConfig, SearchConfig


class ConfigTest(unittest.TestCase):
    def test_default_configs_are_valid(self) -> None:
        self.assertEqual(GameConfig().deck_count, 5)
        self.assertEqual(SearchConfig().sessions_per_candidate, 12)
        self.assertEqual(CountSystem().tag_offset, 0)

    def test_game_config_rejects_invalid_boundaries(self) -> None:
        invalid_kwargs = [
            {"deck_count": 0}, {"player_count": 0}, {"penetration": 0},
            {"penetration": 1}, {"min_bet": 0}, {"min_bet": 10, "max_bet": 5},
            {"starting_bankroll": -1}, {"max_split_hands": 0},
            {"max_double_count": 0}, {"burn_card_count": -1},
            {"burn_card_count": 48, "deck_count": 1},
            {"true_count_rounding": "sideways"},
            {"strategy_ev_model": "sideways"},
            {"finite_ev_max_cards_remaining": -1},
            {"split_dealer_model": "sideways"},
            {"finite_split_max_cards_remaining": -1},
        ]
        for kwargs in invalid_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GameConfig(**kwargs)

    def test_count_system_validates_and_copies_tags(self) -> None:
        with self.assertRaises(ValueError):
            CountSystem("", STARTING_COUNT_TAGS)
        with self.assertRaises(ValueError):
            CountSystem("missing", {"A": 0})
        bad_tags = dict(STARTING_COUNT_TAGS)
        bad_tags["A"] = 0.5
        with self.assertRaises(ValueError):
            CountSystem("fractional", bad_tags)
        with self.assertRaises(ValueError):
            CountSystem("bad-mode", STARTING_COUNT_TAGS, "sideways")

        source = dict(STARTING_COUNT_TAGS)
        system = CountSystem("copy", source)
        source["A"] = 999
        self.assertEqual(system.tags["A"], -2)
        raw = CountSystem("raw", dict.fromkeys(STARTING_COUNT_TAGS, 1), "raw", -20)
        self.assertEqual(raw.tag_offset, 0)
        self.assertEqual(raw.initial_running_count, -20)

    def test_search_config_rejects_nonpositive_work(self) -> None:
        for kwargs in (
            {"rounds": 0}, {"final_rounds": 0}, {"sessions_per_candidate": 0},
            {"worker_count": 0}, {"finalist_count": 0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SearchConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
