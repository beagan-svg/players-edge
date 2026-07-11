import unittest

from spanish_21.config import GameConfig
from spanish_21.simulator import RANK_LIST
from spanish_21.tag_optimizer import (
    brute_force_eor_tag_search,
    exhaustive_tag_vectors,
    normalize_tag_vector,
    score_tag_vector,
    score_tag_vector_on_compositions,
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

    def test_level_one_search_is_exhaustive(self) -> None:
        result = brute_force_eor_tag_search(GameConfig(deck_count=1), tag_level=1, finalist_count=5)
        self.assertEqual(result.tag_level, 1)
        self.assertEqual(result.candidate_count, (3 ** len(RANK_LIST) - 1) // 2)
        self.assertEqual(len(result.finalists), 5)
        self.assertEqual(set(result.best.tags), set(RANK_LIST))
        self.assertGreater(result.best.ev_captured, 0.0)

    def test_exhaustive_vector_generator_count(self) -> None:
        self.assertEqual(len(tuple(exhaustive_tag_vectors(1))), 3 ** len(RANK_LIST))

    def test_composition_score_tracks_removed_count_signal(self) -> None:
        from spanish_21.compositions import reachable_composition_targets

        config = GameConfig(deck_count=1)
        targets = reachable_composition_targets(config, 4, 7, "standing-grid")
        score = score_tag_vector_on_compositions(tuple([1] + [0] * 11), targets, config)
        self.assertIsInstance(score.mse, float)
        self.assertEqual(set(score.tags), set(RANK_LIST))

    def test_composition_score_supports_bounded_no_split_player_target(self) -> None:
        from spanish_21.compositions import reachable_composition_targets

        config = GameConfig(deck_count=1)
        targets = reachable_composition_targets(
            config,
            3,
            11,
            "bounded-no-split-redouble-player",
        )
        score = score_tag_vector_on_compositions(tuple([1] + [0] * 11), targets, config)
        self.assertIsInstance(score.ev_captured, float)


if __name__ == "__main__":
    unittest.main()
