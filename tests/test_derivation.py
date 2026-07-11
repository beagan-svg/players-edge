import unittest

from spanish_21.config import GameConfig
from spanish_21.derivation import (
    derive_count_from_exact_standing_eor,
    exact_standing_eor,
    integer_tags_from_eor,
)
from spanish_21.simulator import RANK_LIST


class DerivationTest(unittest.TestCase):
    def test_standing_eor_covers_every_rank(self) -> None:
        eor = exact_standing_eor(GameConfig(deck_count=1))
        self.assertEqual(set(eor), set(RANK_LIST))
        self.assertTrue(any(value != 0 for value in eor.values()))

    def test_integer_tags_preserve_eor_direction(self) -> None:
        eor = {rank: float(index) for index, rank in enumerate(RANK_LIST)}
        tags = integer_tags_from_eor(eor, max_level=3)
        self.assertLess(tags["A"], tags["K"])

    def test_derived_count_is_reproducible_and_usable(self) -> None:
        first = derive_count_from_exact_standing_eor(GameConfig(deck_count=1))
        second = derive_count_from_exact_standing_eor(GameConfig(deck_count=1))
        self.assertEqual(first, second)
        self.assertEqual(set(first.tags), set(RANK_LIST))
        self.assertEqual(first.method, "EXACT_FINITE_SHOE_STANDING_EOR_PROXY")


if __name__ == "__main__":
    unittest.main()
