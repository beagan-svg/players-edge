import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from spanish_21 import simulator
from spanish_21.candidates import generated_bet_spread_list, generated_candidate_list
from spanish_21.config import CountSystem, GameConfig, SearchConfig
from spanish_21.search import score_candidate
from spanish_21.simulator import (
    DEALER_BLACKJACK,
    Card,
    Hand,
    StrategyCandidate,
    action_after_double,
    basic_action,
    best_action_for_state,
    bet_for_count,
    card_rank,
    card_suit,
    dealer_blackjack_profit,
    dealer_outcome_distribution,
    dealer_should_hit,
    decision_context,
    draw_card,
    hand_value,
    indexed_action,
    insurance_profit,
    is_blackjack,
    is_rank_bonus_21,
    make_shoe,
    play_hand,
    rank_bonus_multiplier,
    settle_hand,
    simulate_session,
    stand_ev,
    stand_ev_finite,
    true_count,
    wager_at_risk,
)


class SimulatorTest(unittest.TestCase):
    def test_card_and_candidate_validation(self) -> None:
        card = Card("A", "spades")
        self.assertEqual((card_rank(card), card_suit(card)), ("A", "spades"))
        self.assertEqual((card_rank("K"), card_suit("K")), ("K", ""))
        with self.assertRaises(ValueError):
            Card("10", "spades")
        with self.assertRaises(ValueError):
            Card("A", "stars")
        with self.assertRaises(ValueError):
            StrategyCandidate("unordered", ((1, 5), (0, 10)), {})
        with self.assertRaises(ValueError):
            StrategyCandidate("duplicate", ((0, 5), (0, 10)), {})
        with self.assertRaises(ValueError):
            StrategyCandidate("negative", ((0, -5),), {})

    def test_hand_value_handles_soft_aces(self) -> None:
        self.assertEqual(hand_value(["A", "9"])[0], 20)
        self.assertEqual(hand_value(["A", "9", "9"])[0], 19)

    def test_half_dollar_payouts_are_not_truncated(self) -> None:
        dealer = [Card("9", "clubs"), Card("8", "clubs")]
        self.assertEqual(settle_hand(Hand(["9", "6"], 5, surrendered=True), dealer), -2.5)
        self.assertEqual(settle_hand(Hand(["A", "K"], 5), dealer), 7.5)

    def test_split_two_card_21_is_not_blackjack(self) -> None:
        cards = [Card("A", "clubs"), Card("K", "clubs")]
        self.assertTrue(is_blackjack(cards))
        self.assertFalse(is_blackjack(cards, from_split=True))
        self.assertEqual(settle_hand(Hand(cards, 5, from_split=True), ["9", "8"]), 5)

    def test_rank_bonuses(self) -> None:
        mixed_678 = [Card("6", "clubs"), Card("7", "diamonds"), Card("8", "hearts")]
        suited_678 = [Card("6", "clubs"), Card("7", "clubs"), Card("8", "clubs")]
        spaded_678 = [Card("6", "spades"), Card("7", "spades"), Card("8", "spades")]
        mixed_777 = [Card("7", "clubs"), Card("7", "diamonds"), Card("7", "hearts")]
        suited_777 = [Card("7", "clubs"), Card("7", "clubs"), Card("7", "clubs")]
        spaded_777 = [Card("7", "spades"), Card("7", "spades"), Card("7", "spades")]
        self.assertEqual(rank_bonus_multiplier(mixed_678), 1.5)
        self.assertEqual(rank_bonus_multiplier(suited_678), 2.0)
        self.assertEqual(rank_bonus_multiplier(spaded_678), 3.0)
        self.assertEqual(rank_bonus_multiplier(mixed_777), 1.5)
        self.assertEqual(rank_bonus_multiplier(suited_777), 2.0)
        self.assertEqual(rank_bonus_multiplier(spaded_777), 3.0)
        self.assertEqual(rank_bonus_multiplier(["A", "K"]), 1.0)
        self.assertFalse(is_rank_bonus_21(["6", "7"]))

    def test_seven_pairs_use_normal_pair_strategy(self) -> None:
        config = GameConfig()
        suited = [Card("7", "hearts"), Card("7", "hearts")]
        mixed = [Card("7", "hearts"), Card("7", "clubs")]
        self.assertEqual(basic_action(suited, Card("7", "spades"), True, True, config), "split")
        self.assertEqual(basic_action(mixed, Card("7", "spades"), True, True, config), "split")

    def test_hidden_card_does_not_change_count_until_exposed(self) -> None:
        shoe = [Card("A", "spades")]
        state = {"running_count": 0.0, "cards_seen": 0.0, "cards_dealt": 0.0}
        card = draw_card(shoe, state, CountSystem(), visible=False)
        self.assertEqual(card.rank, "A")
        self.assertEqual(state, {"running_count": 0.0, "cards_seen": 0.0, "cards_dealt": 1.0})

    def test_fresh_shoe_uses_count_initial_running_count(self) -> None:
        count = CountSystem("raw-start", dict.fromkeys(CountSystem().tags, 0), "raw", -20)
        _, state = simulator.fresh_shoe(GameConfig(), random.Random(1), count)
        self.assertEqual(state["running_count"], -20)

    def test_unbalanced_count_is_centered_over_a_full_deck(self) -> None:
        system = CountSystem("unbalanced", dict.fromkeys(CountSystem().tags, 1))
        config = GameConfig(deck_count=1)
        shoe = make_shoe(config, random.Random(1))
        state = {"running_count": 0.0, "cards_seen": 0.0, "cards_dealt": 0.0}
        while shoe:
            draw_card(shoe, state, system)
        self.assertAlmostEqual(state["running_count"], 0.0)

    def test_shoe_has_exact_spanish_deck_composition(self) -> None:
        shoe = make_shoe(GameConfig(deck_count=2), random.Random(7))
        self.assertEqual(len(shoe), 96)
        for rank in simulator.RANK_LIST:
            self.assertEqual(sum(card.rank == rank for card in shoe), 8)
        for suit in simulator.SUIT_LIST:
            self.assertEqual(sum(card.suit == suit for card in shoe), 24)

    def test_true_count_rounding_is_explicit(self) -> None:
        state = {"running_count": -1.6, "cards_seen": 0.0, "cards_dealt": 192.0}
        self.assertEqual(true_count(state, GameConfig(true_count_rounding="floor")), -2)
        self.assertEqual(true_count(state, GameConfig(true_count_rounding="truncate")), -1)
        state["running_count"] = 1.6
        self.assertEqual(true_count(state, GameConfig(true_count_rounding="nearest")), 2)

    def test_decision_context_tracks_visible_composition_and_penetration(self) -> None:
        config = GameConfig(deck_count=1, penetration=0.75, strategy_ev_model="finite")
        count = CountSystem()
        _, state = simulator.fresh_shoe(config, random.Random(1), count)
        draw_card([Card("A", "spades")], state, count)
        draw_card([Card("K", "spades")], state, count, visible=False)
        context = decision_context(state, config)
        self.assertEqual(context.rank_counts[simulator.RANK_INDEX_BY_RANK["A"]], 3)
        self.assertEqual(context.rank_counts[simulator.RANK_INDEX_BY_RANK["K"]], 4)
        self.assertEqual(context.cards_remaining, 47)
        self.assertEqual(context.cards_until_shuffle, 33)
        self.assertEqual(context.true_count, true_count(state, config))
        self.assertEqual(context.running_count, state["running_count"])
        self.assertAlmostEqual(context.penetration_depth, 3 / 48)

    def test_finite_stand_ev_uses_composition_path(self) -> None:
        config = GameConfig(strategy_ev_model="finite")
        counts = [0] * len(simulator.RANK_LIST)
        counts[simulator.RANK_INDEX_BY_RANK["K"]] = 1
        rank_counts = tuple(counts)
        value = stand_ev_finite(["K", "6"], "6", 5, False, config, rank_counts)
        self.assertIsInstance(value, float)

    def test_finite_stand_ev_respects_split_origin(self) -> None:
        config = GameConfig(strategy_ev_model="finite", bonus_after_split=False)
        rank_counts = tuple([4] * len(simulator.RANK_LIST))
        self.assertEqual(stand_ev_finite(["A", "K"], "9", 5, False, config, rank_counts), 7.5)
        self.assertEqual(stand_ev_finite(["A", "K"], "9", 5, False, config, rank_counts, from_split=True), 5)

    def test_finite_pair_action_uses_split_ev(self) -> None:
        config = GameConfig(strategy_ev_model="finite")
        context = simulator.DecisionContext(
            tuple([4] * len(simulator.RANK_LIST)),
            48,
            36,
            0,
            0.0,
            0.25,
        )
        with patch.object(simulator, "best_action_for_state_finite", return_value=("hit", -1.0)), \
                patch.object(simulator, "split_ev_finite", return_value=1.0) as split_mock:
            self.assertEqual(basic_action(["8", "8"], "6", True, True, config, context=context), "split")
        self.assertEqual(split_mock.call_args.args[3], 0)

        with patch.object(simulator, "best_action_for_state_finite", return_value=("hit", 2.0)), \
                patch.object(simulator, "split_ev_finite", return_value=1.0):
            self.assertEqual(basic_action(["8", "8"], "6", True, True, config, context=context), "hit")

    def test_finite_pair_action_uses_basic_pair_rule_above_split_cutoff(self) -> None:
        config = GameConfig(strategy_ev_model="finite", finite_split_max_cards_remaining=48)
        context = simulator.DecisionContext(
            tuple([20] * len(simulator.RANK_LIST)),
            240,
            180,
            0,
            0.0,
            0.0,
        )
        with patch.object(simulator, "best_action_for_state_finite", return_value=("hit", 2.0)), \
                patch.object(simulator, "split_ev_finite", side_effect=AssertionError("split recursion skipped")):
            self.assertEqual(basic_action(["8", "8"], "6", True, True, config, context=context), "split")

    def test_no_bonus_split_ev_is_exact_on_small_shoe(self) -> None:
        counts = [0] * len(simulator.RANK_LIST)
        for rank in ("2", "3", "4", "9", "J", "Q", "K"):
            counts[simulator.RANK_INDEX_BY_RANK[rank]] = 1
        config = GameConfig(
            bonus_after_split=False,
            max_split_hands=2,
            double_after_split=False,
            redouble_allowed=False,
            double_down_rescue=False,
        )
        value = simulator.split_ev_finite(("8", "8"), "6", 1.0, 0, config, tuple(counts), True)
        self.assertAlmostEqual(value, 0.2476190476190476)

    def test_split_dealer_model_can_use_fast_dealer_approximation(self) -> None:
        counts = [0] * len(simulator.RANK_LIST)
        for rank in ("2", "3", "4", "9", "J", "Q", "K"):
            counts[simulator.RANK_INDEX_BY_RANK[rank]] = 1
        config = GameConfig(
            bonus_after_split=False,
            max_split_hands=2,
            double_after_split=False,
            redouble_allowed=False,
            double_down_rescue=False,
            split_dealer_model="infinite",
        )
        value = simulator.split_ev_finite(("8", "8"), "6", 1.0, 0, config, tuple(counts), True)
        self.assertIsInstance(value, float)

    def test_failed_peek_excludes_dealer_blackjack(self) -> None:
        distribution = dict(dealer_outcome_distribution("A", True, True))
        self.assertNotIn(DEALER_BLACKJACK, distribution)
        self.assertAlmostEqual(sum(distribution.values()), 1.0)
        self.assertNotIn(DEALER_BLACKJACK, dict(dealer_outcome_distribution("K", True, True)))

    def test_no_peek_ev_distinguishes_dealer_blackjack(self) -> None:
        no_peek_distribution = dict(dealer_outcome_distribution("A", True, False))
        self.assertAlmostEqual(no_peek_distribution[DEALER_BLACKJACK], 0.25)
        config = GameConfig(dealer_peeks=False)
        self.assertEqual(stand_ev(["A", "2", "8"], "A", 5, False, config), 2.5)
        self.assertEqual(stand_ev(["A", "K"], "A", 5, False, config), 7.5)
        obo = stand_ev(["9", "7"], "A", 10, True, config)
        full = stand_ev(
            ["9", "7"], "A", 10, True,
            GameConfig(dealer_peeks=False, dealer_blackjack_original_bets_only=False),
        )
        self.assertAlmostEqual(obo - full, 1.25)

    def test_insurance_and_no_peek_original_bets_only(self) -> None:
        self.assertEqual(insurance_profit(2.5, True), 5.0)
        self.assertEqual(insurance_profit(2.5, False), -2.5)
        hands = [Hand(["9", "8"], 20, doubled=True), Hand(["7", "9"], 5, from_split=True)]
        self.assertEqual(dealer_blackjack_profit(hands, 5, GameConfig()), -5)
        full_loss = GameConfig(dealer_blackjack_original_bets_only=False)
        self.assertEqual(dealer_blackjack_profit(hands, 5, full_loss), -25)
        hands[0].surrendered = True
        self.assertEqual(dealer_blackjack_profit(hands, 5, full_loss), -15)

    def test_generated_spreads_cover_wonging_and_negative_thresholds(self) -> None:
        spread_list = generated_bet_spread_list()
        self.assertTrue(any(spread[0] == (-99, 0) for spread in spread_list))
        self.assertTrue(any(any(threshold < 0 and threshold != -99 for threshold, _ in spread) for spread in spread_list))
        self.assertIn(((-99, 5),), spread_list)
        self.assertIn(((-99, 0), (0, 20)), spread_list)
        self.assertEqual(len(generated_candidate_list(25)), 25)

    def test_resplitting_reaches_configured_hand_limit(self) -> None:
        # pop order supplies three more eights, then harmless completing cards.
        shoe = [Card("9", "spades"), Card("9", "hearts"), Card("9", "diamonds"),
                Card("8", "spades"), Card("8", "hearts"), Card("8", "diamonds")]
        state = {"running_count": 0.0, "cards_seen": 0.0, "cards_dealt": 0.0}
        candidate = StrategyCandidate("split", ((-99, 5),), {"pair-8-vs-6:split": -99})
        hands = play_hand(
            Hand([Card("8", "clubs"), Card("8", "diamonds")], 5), Card("6", "clubs"),
            shoe, state, GameConfig(max_split_hands=4), CountSystem(), candidate,
        )
        self.assertEqual(len(hands), 4)
        limited = play_hand(
            Hand([Card("8", "clubs"), Card("8", "diamonds")], 5), Card("6", "clubs"),
            [Card("9", "clubs")],
            {"running_count": 0.0, "cards_seen": 0.0, "cards_dealt": 0.0},
            GameConfig(), CountSystem(), candidate, available_bankroll=5,
        )
        self.assertEqual(len(limited), 1)

    def test_dealer_tail_and_soft_17_rules(self) -> None:
        self.assertEqual(dict(simulator._dealer_tail_distribution(("K", "Q", "2"), True)), {22: 1.0})
        self.assertEqual(dict(simulator._dealer_tail_distribution(("K", "8"), True)), {18: 1.0})
        self.assertEqual(dict(simulator._dealer_tail_distribution(("A", "6"), False)), {17: 1.0})
        self.assertNotEqual(dict(simulator._dealer_tail_distribution(("A", "6"), True)), {17: 1.0})
        self.assertTrue(dealer_should_hit(["A", "6"], GameConfig()))
        self.assertFalse(dealer_should_hit(["A", "6"], GameConfig(dealer_hits_soft_17=False)))
        self.assertTrue(dealer_should_hit(["9", "7"], GameConfig()))
        self.assertFalse(dealer_should_hit(["K", "8"], GameConfig()))
        for upcard in simulator.RANK_LIST:
            for hits_soft_17 in (False, True):
                for failed_peek in (False, True):
                    distribution = dealer_outcome_distribution(upcard, hits_soft_17, failed_peek)
                    self.assertAlmostEqual(sum(probability for _, probability in distribution), 1.0)
                    self.assertTrue(all(outcome in {17, 18, 19, 20, 21, 22, DEALER_BLACKJACK}
                                        for outcome, _ in distribution))

    def test_bet_ramp_clamping_and_wonging(self) -> None:
        config = GameConfig(min_bet=5, max_bet=20)
        candidate = StrategyCandidate("ramp", ((-99, 0), (0, 2), (1, 50)), {})
        self.assertEqual(bet_for_count(candidate, -1, config), 0)
        self.assertEqual(bet_for_count(candidate, 0, config), 5)
        self.assertEqual(bet_for_count(candidate, 1, config), 20)

    def test_forced_first_action_uses_existing_hand_engine(self) -> None:
        config = GameConfig()
        count = CountSystem()
        count_state = {"running_count": 0.0, "cards_seen": 0.0, "cards_dealt": 0.0}
        stood = play_hand(Hand(["K", "6"], 5), "9", [Card("2")], dict(count_state), config, count, None,
                          forced_first_action="stand")
        self.assertEqual(len(stood[0].card_list), 2)
        hit = play_hand(Hand(["K", "6"], 5), "9", [Card("2")], dict(count_state), config, count, None,
                        forced_first_action="hit")
        self.assertEqual(len(hit[0].card_list), 3)
        with self.assertRaises(ValueError):
            play_hand(Hand(["K", "6"], 5), "9", [Card("2")], dict(count_state), config, count, None,
                      forced_first_action="split")

    def test_research_finalist_indices_fire_at_exact_thresholds(self) -> None:
        candidate_a = StrategyCandidate("candidate-a", ((-99, 0), (1, 20)), {
            "hard-16-vs-9:stand": -3,
            "hard-12-vs-2:stand": 3,
        })
        self.assertEqual(indexed_action("hit", ["K", "6"], "9", -4, candidate_a, False, False, False, False), "hit")
        self.assertEqual(indexed_action("hit", ["K", "6"], "9", -3, candidate_a, False, False, False, False), "stand")
        self.assertEqual(indexed_action("hit", ["K", "2"], "2", 2, candidate_a, False, False, False, False), "hit")
        self.assertEqual(indexed_action("hit", ["K", "2"], "2", 3, candidate_a, False, False, False, False), "stand")

        candidate_b = StrategyCandidate("candidate-b", ((-99, 0), (1, 5), (2, 20)), {
            "hard-12-vs-2:stand": -3,
            "hard-15-vs-11:surrender": 1,
        })
        self.assertEqual(indexed_action("hit", ["K", "2"], "2", -4, candidate_b, False, False, False, False), "hit")
        self.assertEqual(indexed_action("hit", ["K", "2"], "2", -3, candidate_b, False, False, False, False), "stand")
        self.assertEqual(indexed_action("hit", ["K", "5"], "A", 0, candidate_b, True, False, False, False), "hit")
        self.assertEqual(indexed_action("hit", ["K", "5"], "A", 1, candidate_b, True, False, False, False), "surrender")

        useful_a = StrategyCandidate("useful-a", ((-99, 0), (1, 20)), {
            "hard-14-vs-5:stand:ge": 0,
            "hard-16-vs-10:surrender:ge": 4,
        })
        self.assertEqual(indexed_action("hit", ["9", "5"], "5", -1, useful_a, True, False, False, False), "hit")
        self.assertEqual(indexed_action("hit", ["9", "5"], "5", 0, useful_a, True, False, False, False), "stand")
        self.assertEqual(indexed_action("hit", ["K", "6"], "K", 3, useful_a, True, False, False, False), "hit")
        self.assertEqual(indexed_action("hit", ["K", "6"], "K", 4, useful_a, True, False, False, False), "surrender")

    def test_basic_pair_strategy_branches(self) -> None:
        config = GameConfig()
        self.assertEqual(basic_action(["A", "A"], "K", True, True, config), "split")
        self.assertEqual(basic_action(["2", "2"], "7", True, True, config), "split")
        self.assertEqual(basic_action(["6", "6"], "6", True, True, config), "split")
        self.assertEqual(basic_action(["9", "9"], "8", True, True, config), "split")
        self.assertNotEqual(basic_action(["9", "9"], "7", True, True, config), "split")

    def test_basic_strategy_table_overrides_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "strategy.json"
            path.write_text(json.dumps({
                "name": "test-table",
                "source": "unit test",
                "rules": {
                    "hard-16-vs-10": "stand",
                    "pair-8-vs-6": "stand",
                    "doubled-hard-16-vs-10": "surrender",
                },
            }))
            config = GameConfig(basic_strategy_table_path=str(path))
            self.assertEqual(basic_action(["K", "6"], "K", False, True, config), "stand")
            self.assertEqual(basic_action(["8", "8"], "6", True, True, config), "stand")
            self.assertEqual(
                action_after_double(Hand(["K", "6"], 10, doubled=True, double_count=1), "K", config),
                "surrender",
            )

    def test_index_key_parsing_precedence_legality_and_conflicts(self) -> None:
        self.assertEqual(simulator.parse_index_key("hard-16-vs-10"), ("hard-16-vs-10", "stand", "ge"))
        self.assertEqual(simulator.parse_index_key("hard-16-vs-10:hit"), ("hard-16-vs-10", "hit", "ge"))
        self.assertEqual(simulator.parse_index_key("hard-16-vs-10:hit:lt"), ("hard-16-vs-10", "hit", "lt"))
        self.assertEqual(simulator.parse_index_key("hard-16-vs-10:hit:oops"), ("hard-16-vs-10:hit", "oops", "ge"))

        candidate = StrategyCandidate("indices", ((-99, 5),), {
            "hard-16-vs-10:stand:ge": 2,
            "hard-16-vs-10:hit:lt": 2,
        })
        self.assertEqual(indexed_action("hit", ["9", "7"], "K", 3, candidate, False, False, False, False), "stand")
        self.assertEqual(indexed_action("stand", ["9", "7"], "K", 1, candidate, False, False, False, False), "hit")
        illegal = StrategyCandidate("illegal", ((-99, 5),), {"hard-16-vs-10:double": -99})
        self.assertEqual(indexed_action("hit", ["9", "7"], "K", 0, illegal, False, False, False, False), "hit")
        conflict = StrategyCandidate("conflict", ((-99, 5),), {
            "hard-16-vs-10:stand:ge": 0,
            "hard-16-vs-10:hit:lt": 5,
        })
        with self.assertRaises(ValueError):
            indexed_action("hit", ["9", "7"], "K", 2, conflict, False, False, False, False)
        generic_surrender = StrategyCandidate(
            "initial-only", ((-99, 5),), {"hard-16-vs-10:surrender": -99}
        )
        self.assertEqual(
            indexed_action("stand", ["9", "7"], "K", 0, generic_surrender, True, False, True, True),
            "stand",
        )
        doubled_surrender = StrategyCandidate(
            "rescue", ((-99, 5),), {"doubled-hard-16-vs-10:surrender": -99}
        )
        self.assertEqual(
            indexed_action("stand", ["9", "7"], "K", 0, doubled_surrender, True, False, True, True),
            "surrender",
        )
        pair_candidate = StrategyCandidate(
            "pair-specific",
            ((-99, 5),),
            {
                "pair-8-vs-11:surrender:ge": -1,
                "hard-16-vs-11:hit:lt": 1,
            },
        )
        self.assertEqual(indexed_action("split", ["8", "8"], "A", -2, pair_candidate, True, True, True, False), "split")
        self.assertEqual(
            indexed_action("split", ["8", "8"], "A", -1, pair_candidate, True, True, True, False),
            "surrender",
        )

    def test_best_action_terminal_and_post_double_actions(self) -> None:
        action, _ = best_action_for_state(
            ("A", "K"), "9", 5, False, 0, True, True,
            True, True, True, True,
        )
        self.assertEqual(action, "stand")
        action, _ = best_action_for_state(
            ("9", "7"), "A", 10, True, 1, True, True,
            True, True, True, True, 3, False, True,
        )
        self.assertIn(action, {"stand", "surrender", "double"})
        for dealer_card in ("A", "K"):
            surrender_action, _ = best_action_for_state(
                ("9", "7"), dealer_card, 5, False, 0, False, True,
                True, False, True, True, 1, False, True,
            )
            self.assertIn(surrender_action, {"stand", "hit", "surrender"})

    def test_illegal_post_double_hit_is_defensively_blocked(self) -> None:
        hand = Hand(["9", "7"], 10, doubled=True, double_count=1)
        state = {"running_count": 0.0, "cards_seen": 0.0, "cards_dealt": 0.0}
        candidate = StrategyCandidate("forced", ((-99, 5),), {})
        with patch.object(simulator, "indexed_action", return_value="hit"):
            result = play_hand(
                hand, "K", [Card("2", "clubs")], state,
                GameConfig(), CountSystem(), candidate,
            )
        self.assertEqual(result[0].card_list, ["9", "7"])

    def test_settlement_every_tier_and_comparison(self) -> None:
        dealer_18 = ["K", "8"]
        self.assertEqual(settle_hand(Hand(["K", "9", "5"], 5), dealer_18), -5)
        self.assertEqual(settle_hand(Hand(["K", "9"], 5), dealer_18), 5)
        self.assertEqual(settle_hand(Hand(["K", "8"], 5), dealer_18), 0)
        self.assertEqual(settle_hand(Hand(["9", "8"], 5), ["K", "9", "5"]), 5)
        self.assertEqual(settle_hand(Hand(["A", "2", "3", "4", "A"], 5), dealer_18), 7.5)
        self.assertEqual(settle_hand(Hand(["A", "2", "3", "4", "5", "6"], 5), dealer_18), 10)
        self.assertEqual(settle_hand(Hand(["A", "A", "2", "3", "4", "5", "5"], 5), dealer_18), 15)
        self.assertEqual(settle_hand(Hand(["6", "7", "8"], 5), dealer_18), 7.5)
        split_bonus_off = GameConfig(bonus_after_split=False)
        self.assertEqual(settle_hand(Hand(["6", "7", "8"], 5, from_split=True), dealer_18, split_bonus_off), 5)
        self.assertEqual(wager_at_risk(Hand(["9", "7"], 10, surrendered=True)), 5)
        self.assertTrue(simulator._can_afford(5, 5, GameConfig(enforce_bankroll=True)))
        self.assertFalse(simulator._can_afford(4, 5, GameConfig(enforce_bankroll=True)))
        self.assertTrue(simulator._can_afford(0, 5, GameConfig(enforce_bankroll=False)))
        self.assertEqual(dealer_blackjack_profit([Hand(["A", "K"], 5)], 5, GameConfig()), 7.5)

    def test_simulation_wong_ruin_blackjack_and_insurance(self) -> None:
        always_wong = StrategyCandidate("wong", ((-99, 0),), {})
        wong_result = simulate_session(GameConfig(), CountSystem(), always_wong, 3, 1)
        self.assertEqual((wong_result.profit, wong_result.rounds), (0, 3))

        too_large = StrategyCandidate("too-large", ((-99, 20),), {})
        ruin = simulate_session(GameConfig(starting_bankroll=5, enforce_bankroll=True), CountSystem(), too_large, 3, 1)
        self.assertTrue(ruin.ruined)
        self.assertEqual(ruin.rounds, 0)

        blackjack_draw_order = [
            Card("2", "clubs"), Card("9", "clubs"), Card("A", "spades"),
            Card("8", "diamonds"), Card("J", "hearts"),
        ]
        insurance_candidate = StrategyCandidate("insured", ((-99, 5),), {}, -99)
        with patch.object(simulator, "make_shoe", return_value=list(reversed(blackjack_draw_order))):
            insured = simulate_session(
                GameConfig(deck_count=1, player_count=1, burn_card_count=1, penetration=0.99),
                CountSystem(), insurance_candidate, 1, 1,
            )
        self.assertEqual(insured.profit, 0)

    def test_candidate_names_do_not_change_shoe_seeds(self) -> None:
        first = StrategyCandidate("a", ((-99, 5), (2, 20)), {})
        second = StrategyCandidate("a-much-longer-name", ((-99, 5), (2, 20)), {})
        search_config = SearchConfig(rounds=40, sessions_per_candidate=2, worker_count=1)
        first_score = score_candidate((GameConfig(), CountSystem(), search_config, first))
        second_score = score_candidate((GameConfig(), CountSystem(), search_config, second))
        self.assertEqual(first_score.session_profit_list, second_score.session_profit_list)

    def test_simulate_session_runs(self) -> None:
        candidate = StrategyCandidate("test", ((-99, 5), (2, 10), (4, 20)), {})
        result = simulate_session(GameConfig(), CountSystem(), candidate, rounds=25, seed=1)
        self.assertEqual(result.rounds, 25)
        self.assertIsInstance(result.profit, float)
        self.assertEqual(result, simulate_session(GameConfig(), CountSystem(), candidate, rounds=25, seed=1))


if __name__ == "__main__":
    unittest.main()
