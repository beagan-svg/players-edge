import unittest
from unittest.mock import patch

from spanish_21 import candidates, search
from spanish_21.config import CountSystem, GameConfig, SearchConfig
from spanish_21.simulator import SessionResult, StrategyCandidate

FLAT = StrategyCandidate("flat", ((-99, 5),), {})


class SearchTest(unittest.TestCase):
    def test_candidate_score_statistics(self) -> None:
        result_list = (
            SessionResult(400, -100, 100, False, 350, 175),
            SessionResult(0, -500, 60, True, 0, 500),
        )
        score = search.CandidateScore(FLAT, -300.0, 0.0, [-100.0, -500.0], result_list)
        self.assertAlmostEqual(score.standard_deviation, 282.842712, places=5)
        self.assertEqual(score.variance, 80_000)
        self.assertEqual(score.ruin_rate, 0.5)
        self.assertEqual(score.average_maximum_drawdown, 337.5)
        self.assertEqual(score.worst_maximum_drawdown, 500)
        self.assertEqual(score.average_completed_rounds, 80)
        self.assertEqual(score.bankroll_loss_rate(0.25), 1)
        self.assertEqual(score.bankroll_loss_rate(0.50), 0.5)
        self.assertEqual(score.final_bankroll_percentile(50), 200)
        with self.assertRaises(ValueError):
            score.bankroll_loss_rate(2)
        with self.assertRaises(ValueError):
            score.final_bankroll_percentile(101)

        score = search.CandidateScore(FLAT, 2.0, 1.0, [1.0, 3.0])
        self.assertAlmostEqual(score.standard_error, 1.0)
        self.assertAlmostEqual(score.lower_95, 0.04)
        singleton = search.CandidateScore(FLAT, 2.0, 1.0, [2.0])
        self.assertEqual(singleton.standard_error, 0)

    def test_all_candidate_builders_are_nonempty_unique_and_valid(self) -> None:
        named_builder_list = [
            candidates.starting_candidate_list, candidates.bet_only_candidate_list,
            candidates.broad_index_candidate_list,
        ]
        for builder in named_builder_list:
            with self.subTest(builder=builder.__name__):
                candidate_list = builder()
                self.assertTrue(candidate_list)
                self.assertEqual(len(candidate_list), len({candidate.name for candidate in candidate_list}))

        spread_list = candidates.generated_bet_spread_list()
        self.assertEqual(len(spread_list), len(set(spread_list)))
        for spread in spread_list:
            threshold_list = [threshold for threshold, _ in spread]
            positive_bet_list = [bet for _, bet in spread if bet > 0]
            self.assertEqual(threshold_list, sorted(set(threshold_list)))
            self.assertEqual(positive_bet_list, sorted(positive_bet_list))

        sheet_list = candidates.generated_index_sheet_list()
        self.assertEqual(len(sheet_list), len({tuple(sorted(sheet.items())) for sheet in sheet_list}))
        self.assertTrue(all(candidates._index_sheet_is_unambiguous(sheet) for sheet in sheet_list))
        self.assertFalse(candidates._index_sheet_is_unambiguous({
            "hard-17-vs-10:surrender": -3,
            "hard-17-vs-10:stand": -3,
        }))

    def test_candidate_stream_is_bounded_and_insurance_variants_are_complete(self) -> None:
        self.assertEqual(len(candidates.generated_candidate_list(43)), 43)
        with self.assertRaises(ValueError):
            candidates.generated_candidate_list(0)
        variant_list = candidates.insurance_variant_list([FLAT])
        self.assertEqual(len(variant_list), 11)
        self.assertEqual({candidate.insurance_true_count for candidate in variant_list}, {None, *range(-1, 9)})

    def test_comprehensive_indices_and_combinations(self) -> None:
        candidate_list = candidates.comprehensive_index_candidate_list(((-99, 5),))
        self.assertGreater(len(candidate_list), 60_000)
        key_set = {next(iter(candidate.index_by_key)) for candidate in candidate_list if candidate.index_by_key}
        self.assertIn("hard-16-vs-10:stand", key_set)
        self.assertIn("doubled-soft-18-vs-11:surrender", key_set)
        self.assertIn("5card-hard-17-vs-10:hit", key_set)
        first = StrategyCandidate("one", ((-99, 5),), {"hard-16-vs-10:stand": 0})
        second = StrategyCandidate("two", ((-99, 5),), {"hard-15-vs-10:surrender": 1})
        third = StrategyCandidate("three", ((-99, 5),), {"hard-14-vs-10:stand": 2})
        combined = candidates.combine_index_finalists([first, second, third])
        self.assertEqual(len(combined), 7)

    def test_count_builders_are_effectively_unique_and_faces_are_tied(self) -> None:
        for system_list in (candidates.fallback_count_system_list(), candidates.generated_count_system_list()):
            signature_set = {candidates._effective_tag_signature(dict(system.tags)) for system in system_list}
            self.assertEqual(len(signature_set), len(system_list))
            self.assertTrue(all(system.tags["J"] == system.tags["Q"] == system.tags["K"] for system in system_list))

    def test_scoring_functions_are_reproducible_and_sorted(self) -> None:
        game = GameConfig()
        count = CountSystem()
        config = SearchConfig(rounds=5, sessions_per_candidate=2, worker_count=1)
        first = search.score_candidate((game, count, config, FLAT))
        second = search.validate_candidate(game, count, config, FLAT)
        self.assertEqual(first.session_profit_list, second.session_profit_list)
        self.assertEqual(search.score_session((game, count, FLAT, 5, 21)), first.session_profit_list[0])

        other = StrategyCandidate("other", ((-99, 5), (1, 10)), {})
        strategy_scores = search.search_strategies(game, count, config, [FLAT, other])
        self.assertGreaterEqual(strategy_scores[0].average_profit, strategy_scores[-1].average_profit)
        count_scores = search.search_count_system_probes(game, config, [count])
        self.assertEqual(count_scores[0][0], count)
        ruin_score = search.score_candidate((
            GameConfig(starting_bankroll=5, enforce_bankroll=True),
            count,
            SearchConfig(rounds=2, sessions_per_candidate=2, worker_count=1),
            StrategyCandidate("unaffordable", ((-99, 20),), {}),
        ))
        self.assertEqual(ruin_score.ruin_rate, 1)
        self.assertEqual(ruin_score.average_completed_rounds, 0)
        with patch.object(search, "score_candidate", return_value=search.CandidateScore(FLAT, 0, 0, [0])):
            self.assertEqual(len(search.search_strategies(game, count, config)), len(candidates.starting_candidate_list()))

    def test_lt_index_rules_and_candidate_stream(self) -> None:
        self.assertTrue(candidates._index_sheet_is_unambiguous({
            "hard-17-vs-11:hit:lt": -1,
            "hard-16-vs-10:stand:lt": 2,
        }))
        self.assertFalse(candidates._index_sheet_is_unambiguous({
            "hard-16-vs-10:stand:lt": 2,
            "hard-16-vs-10:hit:lt": 2,
        }))
        stream = candidates.generated_candidate_iter()
        self.assertEqual(next(stream).name, candidates.starting_candidate_list()[0].name)

    def test_count_system_probe_paths(self) -> None:
        game = GameConfig()
        count = CountSystem()
        config = SearchConfig(rounds=5, sessions_per_candidate=2, worker_count=1)
        probe_count, probe_score = search.score_count_system_probe((game, count, config))
        self.assertEqual(probe_count, count)
        self.assertIn(probe_score.candidate.name, {c.name for c in candidates.count_probe_candidate_list()})
        ranked = search.search_count_system_probes(game, config, [count])
        self.assertEqual(ranked[0][0], count)

    def test_session_seed_and_notebook_safe_mapping(self) -> None:
        config = SearchConfig(seed=10)
        self.assertEqual(search._session_seed(config, 2), 20_016)
        self.assertEqual(search._mapped(lambda value: value * 2, [1, 2], 1), [2, 4])
        with patch.object(search.__main__, "__file__", "<stdin>"):
            self.assertEqual(search._mapped(abs, [-2], 4), [2])

    def test_staged_orchestrators_keep_finalists_without_running_large_jobs(self) -> None:
        game = GameConfig()
        count = CountSystem()
        config = SearchConfig(rounds=10, sessions_per_candidate=2, worker_count=1, final_rounds=20, finalist_count=2)

        def fake_search(_game, _count, _config, candidate_list=None):
            candidates = list(candidate_list or [FLAT])
            return [search.CandidateScore(candidate, float(len(candidates) - index), 1.0, [1.0])
                    for index, candidate in enumerate(candidates[:4])]

        staged_strategy_functions = [
            search.staged_search, search.staged_index_sweep,
        ]
        with patch.object(search, "search_strategies", side_effect=fake_search):
            for function in staged_strategy_functions:
                with self.subTest(function=function.__name__):
                    self.assertTrue(function(game, count, config))

        count_result = [(count, search.CandidateScore(FLAT, 1.0, 1.0, [1.0]))]
        with patch.object(search, "search_count_system_probes", return_value=count_result):
            self.assertEqual(search.staged_count_sweep(game, config), count_result)
        with patch.object(search, "search_count_system_probes", return_value=count_result), \
             patch.object(search, "staged_search", return_value=[count_result[0][1]]):
            self.assertEqual(search.staged_joint_count_search(game, config), count_result)

        tiny_index_list = [FLAT, StrategyCandidate("one-index", ((-99, 5),), {"hard-16-vs-10:stand": 0})]
        with patch.object(search, "search_strategies", side_effect=fake_search), \
             patch.object(candidates, "comprehensive_index_candidate_list", return_value=tiny_index_list):
            self.assertTrue(search.staged_comprehensive_index_sweep(game, count, config))


if __name__ == "__main__":
    unittest.main()
