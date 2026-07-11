import unittest

from spanish_21.config import GameConfig
from spanish_21.simulator import RANK_LIST
from spanish_21.tag_optimizer import (
    brute_force_composition_tag_search,
    brute_force_eor_tag_search,
    normalize_tag_vector,
    score_tag_vector,
)


class TagOptimizerTest(unittest.TestCase):
    def test_normalize_orients_sign_to_target(self) -> None:
        target = tuple(float(index) for index, _ in enumerate(RANK_LIST))
        positive = normalize_tag_vector(tuple(range(len(RANK_LIST))), target)
        negative = normalize_tag_vector(tuple(-index for index, _ in enumerate(RANK_LIST)), target)
        self.assertEqual(positive, negative)

    def test_score_perfect_linear_tags(self) -> None:
        eor = {rank: float(index) for index, rank in enumerate(RANK_LIST)}
        tags = tuple(range(len(RANK_LIST)))
        score = score_tag_vector(tags, eor, GameConfig(deck_count=1))
        self.assertAlmostEqual(score.mse, 0.0)
        self.assertAlmostEqual(score.correlation, 1.0)
        self.assertAlmostEqual(score.ev_captured, 1.0)

    def test_level_one_search_is_exhaustive_and_reproducible(self) -> None:
        first = brute_force_eor_tag_search(GameConfig(deck_count=1), tag_level=1, finalist_count=5)
        second = brute_force_eor_tag_search(GameConfig(deck_count=1), tag_level=1, finalist_count=5)
        self.assertEqual(first, second)
        self.assertEqual(first.tag_level, 1)
        self.assertEqual(first.candidate_count, (3 ** len(RANK_LIST) - 1) // 2)
        self.assertEqual(len(first.finalists), 5)
        self.assertEqual(set(first.best.tags), set(RANK_LIST))
        self.assertGreater(first.best.ev_captured, 0.0)

    def test_composition_score_tracks_removed_count_signal(self) -> None:
        result = brute_force_composition_tag_search(
            GameConfig(deck_count=1),
            tag_level=1,
            finalist_count=3,
            sample_count=8,
            seed=7,
        )
        self.assertEqual(result.candidate_count, (3 ** len(RANK_LIST) - 1) // 2)
        self.assertEqual(result.target_summary["kind"], "reachable_composition_exact_standing_grid_ev")
        self.assertEqual(len(result.finalists), 3)
        self.assertGreaterEqual(result.best.ev_captured, 0.0)


if __name__ == "__main__":
    unittest.main()
