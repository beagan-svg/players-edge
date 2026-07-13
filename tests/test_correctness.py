"""Invariant and golden-regression tests for the simulation model."""

import random
import unittest

from spanish_21 import candidates
from spanish_21.config import CountSystem, GameConfig
from spanish_21.simulator import (
    DEALER_BLACKJACK,
    Hand,
    StrategyCandidate,
    dealer_outcome_distribution,
    draw_card,
    make_shoe,
    settle_hand,
    simulate_session,
)

FLAT = StrategyCandidate("flat", ((-99, 5),), {})


class GoldenRegressionTest(unittest.TestCase):
    def test_flat_session_profit_is_pinned_per_seed(self) -> None:
        expected_by_seed = {1: -350.0, 21: -145.0, 99: -362.5}
        for seed, expected_profit in expected_by_seed.items():
            with self.subTest(seed=seed):
                result = simulate_for_seed(seed)
                self.assertEqual(result.profit, expected_profit)
                self.assertEqual(result.rounds, 2000)

    def test_session_is_fully_deterministic(self) -> None:
        first = simulate_for_seed(21)
        second = simulate_for_seed(21)
        self.assertEqual(first, second)


class DealerModelInvariantTest(unittest.TestCase):
    def test_distribution_is_a_probability_distribution_everywhere(self) -> None:
        valid_outcomes = {17, 18, 19, 20, 21, 22, DEALER_BLACKJACK}
        for upcard in ("A", "2", "3", "4", "5", "6", "7", "8", "9", "J", "Q", "K"):
            for hits_soft_17 in (False, True):
                for failed_peek in (False, True):
                    distribution = dict(dealer_outcome_distribution(upcard, hits_soft_17, failed_peek))
                    self.assertAlmostEqual(sum(distribution.values()), 1.0)
                    self.assertTrue(set(distribution).issubset(valid_outcomes))
                    self.assertTrue(all(probability >= 0 for probability in distribution.values()))

    def test_failed_peek_removes_dealer_blackjack_mass(self) -> None:
        for upcard in ("A", "J", "Q", "K"):
            self.assertNotIn(DEALER_BLACKJACK, dict(dealer_outcome_distribution(upcard, True, True)))

    def test_dealer_six_bust_probability_is_pinned(self) -> None:
        distribution = dict(dealer_outcome_distribution("6", True, False))
        self.assertAlmostEqual(distribution[22], 0.401407, places=6)


class SettlementInvariantTest(unittest.TestCase):
    def test_plain_outcomes_are_antisymmetric(self) -> None:
        dealer_19 = ["K", "9"]
        self.assertEqual(settle_hand(Hand(["K", "9"], 10), dealer_19), 0.0)
        self.assertEqual(settle_hand(Hand(["K", "8"], 10), dealer_19), -10)
        self.assertEqual(settle_hand(Hand(["K", "9", "5"], 10), dealer_19), -10)
        self.assertEqual(settle_hand(Hand(["A", "8"], 10), dealer_19), 0.0)

    def test_dealer_bust_pays_every_standing_player(self) -> None:
        dealer_bust = ["K", "6", "K"]
        self.assertEqual(settle_hand(Hand(["9", "7"], 10), dealer_bust), 10)
        self.assertEqual(settle_hand(Hand(["9", "8"], 5), dealer_bust), 5)

    def test_surrender_only_forfeits_half(self) -> None:
        self.assertEqual(settle_hand(Hand(["9", "7"], 10, surrendered=True), ["K", "9"]), -5)


class CountCenteringInvariantTest(unittest.TestCase):
    def test_every_named_system_returns_to_zero_over_a_full_deck(self) -> None:
        config = GameConfig(deck_count=1)
        for system in candidates.fallback_count_system_list() + candidates.generated_count_system_list()[:25]:
            with self.subTest(system=system.name):
                shoe = make_shoe(config, random.Random(7))
                state = {"running_count": 0.0, "cards_seen": 0.0, "cards_dealt": 0.0}
                while shoe:
                    draw_card(shoe, state, system)
                self.assertAlmostEqual(state["running_count"], 0.0)

    def test_balanced_systems_are_zero_centered(self) -> None:
        self.assertEqual(CountSystem().tag_offset, 0)
        unbalanced = CountSystem("unbalanced", dict.fromkeys(CountSystem().tags, 1))
        self.assertEqual(unbalanced.tag_offset, 1)


def simulate_for_seed(seed: int):
    return simulate_session(GameConfig(), CountSystem(), FLAT, 2000, seed)


if __name__ == "__main__":
    unittest.main()
