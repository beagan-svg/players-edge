import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from spanish_21 import index_solver
from spanish_21.config import CountSystem, GameConfig
from spanish_21.simulator import Card, Hand, StrategyCandidate

FLAT = StrategyCandidate("flat", ((-99, 5),), {})


def _write_candidate_file(directory: str) -> str:
    path = Path(directory) / "candidate.json"
    path.write_text(json.dumps({
        "candidate": {
            "name": "flat",
            "bet_by_true_count": [[-99, 5]],
            "index_by_key": {},
            "insurance_true_count": None,
        },
    }))
    return str(path)


class IndexSolverTest(unittest.TestCase):
    def test_initial_state_classification(self) -> None:
        self.assertEqual(index_solver._initial_state(["K", "4"], "5", False), "hard-14-vs-5")
        self.assertEqual(index_solver._initial_state(["8", "8"], "K", True), "pair-8-vs-10")
        self.assertEqual(index_solver._initial_state(["A", "7"], "9", False), "soft-18-vs-9")
        suited_sevens = [Card("7", "spades"), Card("7", "spades")]
        self.assertEqual(index_solver._initial_state(suited_sevens, Card("7", "clubs"), True), "pair-7-vs-7")

    def test_walker_count_basis_uses_player_hand_but_not_live_upcard(self) -> None:
        tags = dict.fromkeys(CountSystem().tags, 0)
        tags.update({"5": 1, "K": -1})
        count = CountSystem("test", tags)
        config = GameConfig(true_count_rounding="nearest")
        start_state = {"running_count": 0.0, "cards_seen": 0.0, "cards_dealt": 0.0}
        live_state = {"running_count": -1.0, "cards_seen": 1.0, "cards_dealt": 1.0}
        self.assertEqual(
            index_solver._index_true_count("walker", live_state, start_state, ["5", "5"], config, count),
            0,
        )
        self.assertEqual(index_solver._index_true_count("live", live_state, start_state, ["5", "5"], config, count), 0)
        high_start = {"running_count": 8.0, "cards_seen": 48.0, "cards_dealt": 48.0}
        self.assertEqual(
            index_solver._index_true_count("walker", live_state, high_start, ["5", "5"], config, count),
            3,
        )

    def test_threshold_aggregation_handles_both_directions(self) -> None:
        session = {
            ("hard-14-vs-5", 2, "stand"): (10, 5.0),
            ("hard-14-vs-5", -2, "stand"): (4, -1.0),
        }
        with patch.object(index_solver, "simulate_index_session", return_value=session):
            result_list = index_solver.solve_indices(
                GameConfig(), CountSystem(), FLAT, 100, 2, 21, 1, -3, 3, 1,
            )
        ge_result = next(
            result for result in result_list
            if result["index_key"] == "hard-14-vs-5:stand:ge" and result["threshold"] == 2
        )
        self.assertEqual(ge_result["occurrences"], 20)
        self.assertEqual(ge_result["delta_ev_per_round"], 0.05)
        self.assertEqual(ge_result["lower_95"], 0.05)
        lt_result = next(
            result for result in result_list
            if result["index_key"] == "hard-14-vs-5:stand:lt" and result["threshold"] == 0
        )
        self.assertEqual(lt_result["occurrences"], 8)

    def test_minimum_occurrences_filters_weak_signals(self) -> None:
        session = {("hard-14-vs-5", 2, "stand"): (3, 1.0)}
        with patch.object(index_solver, "simulate_index_session", return_value=session):
            result_list = index_solver.solve_indices(
                GameConfig(), CountSystem(), FLAT, 100, 2, 21, 1, -1, 3, 500,
            )
        self.assertEqual(result_list, [])

    def test_selected_index_sheet_keeps_positive_nonconflicting_rules(self) -> None:
        result_list = [
            {"index_key": "hard-16-vs-10:surrender:ge", "threshold": 0, "lower_95": 0.2},
            {"index_key": "hard-16-vs-10:hit:lt", "threshold": 0, "lower_95": 0.1},
            {"index_key": "hard-16-vs-10:stand:ge", "threshold": 0, "lower_95": 0.3},
            {"index_key": "hard-15-vs-9:surrender:ge", "threshold": 2, "lower_95": -0.1},
        ]
        sheet = index_solver.selected_index_sheet(result_list, 0.0, 10, -3, 3)
        self.assertEqual(sheet, {
            "hard-16-vs-10:surrender:ge": 0,
            "hard-16-vs-10:hit:lt": 0,
        })

    def test_selected_index_sheet_respects_rule_cap(self) -> None:
        result_list = [
            {"index_key": "hard-16-vs-10:surrender:ge", "threshold": 0, "lower_95": 0.2},
            {"index_key": "hard-15-vs-10:surrender:ge", "threshold": 1, "lower_95": 0.1},
        ]
        sheet = index_solver.selected_index_sheet(result_list, 0.0, 1, -3, 3)
        self.assertEqual(list(sheet), ["hard-16-vs-10:surrender:ge"])

    def test_write_candidate_file_preserves_count_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/candidate.json"
            count = CountSystem("raw-count", CountSystem().tags, "raw", -20)
            index_solver.write_candidate_file(
                path,
                count,
                FLAT,
                {"hard-16-vs-10:surrender:ge": 0},
                "indexed",
            )
            payload = json.loads(Path(path).read_text())
        self.assertEqual(payload["candidate"]["name"], "indexed")
        self.assertEqual(payload["candidate"]["index_by_key"], {"hard-16-vs-10:surrender:ge": 0})
        self.assertEqual(payload["count_system"]["tag_offset_mode"], "raw")
        self.assertEqual(payload["count_system"]["initial_running_count"], -20)

    def test_branch_profit_is_deterministic_and_shoe_safe(self) -> None:
        hands = [Hand([Card("K", "clubs"), Card("6", "clubs")], 5.0)]
        shoe = [Card("5", "hearts"), Card("4", "diamonds"), Card("3", "spades"), Card("9", "clubs")]
        state = {"running_count": 0.0, "cards_seen": 0.0, "cards_dealt": 0.0}
        first = index_solver._branch_profit(
            "stand", hands, Card("9", "hearts"), Card("7", "spades"),
            shoe, state, GameConfig(), CountSystem(), True,
        )
        second = index_solver._branch_profit(
            "stand", hands, Card("9", "hearts"), Card("7", "spades"),
            shoe, state, GameConfig(), CountSystem(), True,
        )
        self.assertIsInstance(first, float)
        self.assertEqual(first, second)
        self.assertEqual(len(shoe), 4)

    def test_branch_profit_handles_dealer_blackjack(self) -> None:
        hands = [Hand([Card("K", "clubs"), Card("6", "clubs")], 5.0)]
        shoe = [Card("5", "hearts"), Card("4", "diamonds"), Card("3", "spades")]
        state = {"running_count": 0.0, "cards_seen": 0.0, "cards_dealt": 0.0}
        profit = index_solver._branch_profit(
            "stand", hands, Card("A", "hearts"), Card("K", "spades"),
            shoe, state, GameConfig(), CountSystem(), False,
        )
        self.assertEqual(profit, -5.0)

    def test_simulate_index_session_returns_bucketed_deltas(self) -> None:
        task = (GameConfig(), CountSystem(), FLAT, 400, 21, -3, 3, "live")
        bucket = index_solver.simulate_index_session(task)
        self.assertTrue(bucket)
        for (state, count, action), (occurrences, delta) in bucket.items():
            self.assertIsInstance(state, str)
            self.assertIsInstance(count, int)
            self.assertIn(action, {"hit", "stand", "double", "split", "surrender"})
            self.assertIsInstance(occurrences, int)
            self.assertIsInstance(delta, float)

    def test_main_runs_end_to_end_and_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            candidate_path = _write_candidate_file(directory)
            output_path = f"{directory}/index-discovery.json"
            argv = [
                "index-solver", "--candidate-file", candidate_path,
                "--rounds", "300", "--sessions", "2", "--workers", "1",
                "--minimum-true-count", "-3", "--maximum-true-count", "3",
                "--minimum-occurrences", "1", "--seed", "21",
                "--true-count-rounding", "nearest", "--no-bonus-after-split", "--count-basis", "walker",
                "--output-json", output_path,
            ]
            with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
                index_solver.main()
            payload = json.loads(Path(output_path).read_text())
            self.assertEqual(payload["sessions"], 2)
            self.assertEqual(payload["rounds_per_session"], 300)
            self.assertEqual(payload["game_config"]["true_count_rounding"], "nearest")
            self.assertFalse(payload["game_config"]["bonus_after_split"])
            self.assertEqual(payload["count_basis"], "walker")
            self.assertEqual(payload["count_system"]["tag_offset_mode"], "centered")
            self.assertEqual(payload["count_system"]["initial_running_count"], 0.0)
            self.assertIn("results", payload)

    def test_main_rejects_single_session(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            candidate_path = _write_candidate_file(directory)
            argv = ["index-solver", "--candidate-file", candidate_path, "--sessions", "1"]
            with patch.object(sys, "argv", argv), self.assertRaises(ValueError):
                index_solver.main()


if __name__ == "__main__":
    unittest.main()
