import unittest

from spanish_21.compositions import (
    composition_after_dealing,
    composition_ev,
    reachable_composition_targets,
    shuffled_rank_shoe,
)
from spanish_21.config import GameConfig
from spanish_21.exact import total_cards
from spanish_21.simulator import RANK_LIST


class CompositionTargetTest(unittest.TestCase):
    def test_shuffled_rank_shoe_has_spanish_counts(self) -> None:
        config = GameConfig(deck_count=2)
        shoe = shuffled_rank_shoe(config, __import__("random").Random(7))
        self.assertEqual(len(shoe), 96)
        for rank in RANK_LIST:
            self.assertEqual(shoe.count(rank), 8)

    def test_composition_after_dealing_is_reachable(self) -> None:
        config = GameConfig(deck_count=1)
        counts = composition_after_dealing(config, ("A", "2", "K"))
        self.assertEqual(total_cards(counts), 45)
        removed = tuple(4 - count for count in counts)
        self.assertEqual(sum(removed), 3)

    def test_targets_are_deterministic_and_reachable(self) -> None:
        config = GameConfig(deck_count=1)
        first = reachable_composition_targets(config, 6, 99)
        second = reachable_composition_targets(config, 6, 99)
        self.assertEqual(first, second)
        self.assertEqual(first[0].cards_dealt, 0)
        for target in first:
            self.assertEqual(target.cards_remaining + target.cards_dealt, 48)
            self.assertIsInstance(target.ev, float)

    def test_ev_target_is_selectable(self) -> None:
        config = GameConfig(deck_count=1)
        counts = composition_after_dealing(config, ("A", "2", "K"))
        standing = composition_ev(config, counts, "standing-grid")
        player = composition_ev(config, counts, "bounded-no-split-redouble-player")
        self.assertNotEqual(standing, player)


if __name__ == "__main__":
    unittest.main()
