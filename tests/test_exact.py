import unittest

from spanish_21.config import GameConfig
from spanish_21.exact import (
    DEALER_BLACKJACK,
    draw_probabilities,
    exact_dealer_outcome_distribution,
    exact_stand_ev,
    fresh_rank_counts,
    remove_rank,
    total_cards,
)
from spanish_21.simulator import dealer_outcome_distribution


class ExactFiniteShoeTest(unittest.TestCase):
    def test_fresh_rank_counts_match_spanish_shoe(self) -> None:
        counts = fresh_rank_counts(5)
        self.assertEqual(total_cards(counts), 240)
        self.assertTrue(all(count == 20 for count in counts))
        self.assertAlmostEqual(sum(probability for _, probability in draw_probabilities(counts)), 1.0)

    def test_remove_rank_validates_availability(self) -> None:
        counts = fresh_rank_counts(1)
        for _ in range(4):
            counts = remove_rank(counts, "A")
        with self.assertRaises(ValueError):
            remove_rank(counts, "A")

    def test_exact_dealer_distribution_sums_to_one(self) -> None:
        config = GameConfig(deck_count=1)
        counts = remove_rank(fresh_rank_counts(1), "6")
        distribution = exact_dealer_outcome_distribution("6", counts, config)
        self.assertAlmostEqual(sum(probability for _, probability in distribution), 1.0)
        self.assertTrue(all(outcome in {17, 18, 19, 20, 21, 22, DEALER_BLACKJACK} for outcome, _ in distribution))

    def test_failed_peek_conditions_out_blackjack(self) -> None:
        config = GameConfig(deck_count=1)
        counts = remove_rank(fresh_rank_counts(1), "A")
        distribution = dict(exact_dealer_outcome_distribution("A", counts, config, peek_no_blackjack=True))
        self.assertNotIn(DEALER_BLACKJACK, distribution)
        self.assertAlmostEqual(sum(distribution.values()), 1.0)

    def test_exact_differs_from_infinite_deck_when_composition_is_skewed(self) -> None:
        config = GameConfig(deck_count=1)
        counts = fresh_rank_counts(1)
        for rank in ["J", "Q", "K", "A", "A", "A"]:
            counts = remove_rank(counts, rank)
        exact = dict(exact_dealer_outcome_distribution("6", remove_rank(counts, "6"), config))
        approximate = dict(dealer_outcome_distribution("6", True, False))
        self.assertNotAlmostEqual(exact[22], approximate[22], places=3)

    def test_exact_stand_ev_is_finite_and_directional(self) -> None:
        config = GameConfig(deck_count=1)
        counts = fresh_rank_counts(1)
        for rank in ("K", "9", "6"):
            counts = remove_rank(counts, rank)
        strong = exact_stand_ev(("K", "9"), "6", counts, 1.0, config)
        weak = exact_stand_ev(("K", "2"), "6", counts, 1.0, config)
        self.assertGreater(strong, weak)


if __name__ == "__main__":
    unittest.main()
