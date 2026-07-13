import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from spanish_21 import candidates, cli, search
from spanish_21.config import CountSystem
from spanish_21.simulator import SessionResult, StrategyCandidate

CANDIDATE = StrategyCandidate("cli-test", ((-99, 5),), {})
SCORE = search.CandidateScore(CANDIDATE, 2.5, 0.5, [2.5])


class CliTest(unittest.TestCase):
    def run_cli(self, *argument_list: str) -> str:
        output = io.StringIO()
        with patch.object(sys, "argv", ["spanish-21", *argument_list]), redirect_stdout(output):
            cli.main()
        return output.getvalue()

    def test_validation_output_modes(self) -> None:
        indexed = StrategyCandidate("two-indices", ((-99, 5),), {
            "hard-12-vs-2:stand": 1,
            "hard-16-vs-10:stand": 2,
        })
        with patch.object(cli, "validate_candidate", return_value=SCORE) as component_mock, \
                patch.object(cli, "candidate_from_file", return_value=indexed), \
                patch.object(cli, "count_system_from_file", return_value=CountSystem()):
            output = self.run_cli("--candidate-file", "unused.json", "--compare-index-components", "--rounds", "1")
            self.assertEqual(component_mock.call_count, 4)
            self.assertIn("only-hard-12-vs-2:stand", output)

    def test_count_sweep_output_modes(self) -> None:
        count_result = [(CountSystem(), SCORE)]
        with patch.object(cli, "staged_count_sweep", return_value=count_result):
            self.assertIn("average_profit", self.run_cli("--staged-count-sweep"))
        with patch.object(cli, "staged_joint_count_search", return_value=count_result):
            self.assertIn("average_profit", self.run_cli("--staged-joint-count-sweep"))

    def test_every_strategy_dispatch_mode(self) -> None:
        direct_mode_list = [
            ("--staged", "staged_search"),
            ("--staged-index-sweep", "staged_index_sweep"),
            ("--staged-comprehensive-index-sweep", "staged_comprehensive_index_sweep"),
        ]
        for flag, function_name in direct_mode_list:
            with self.subTest(flag=flag), patch.object(cli, function_name, return_value=[SCORE]):
                self.assertIn("cli-test", self.run_cli(flag, "--final-rounds", "1"))

        search_mode_list = ["--index-sweep", "--bet-only"]
        for flag in search_mode_list:
            with self.subTest(flag=flag), patch.object(cli, "search_strategies", return_value=[SCORE]):
                self.assertIn("cli-test", self.run_cli(flag, "--rounds", "1"))

        with patch.object(cli, "search_strategies", return_value=[SCORE]):
            output = self.run_cli("--all-counts", "--rounds", "1")
            self.assertEqual(output.count("count_system="), len(candidates.fallback_count_system_list()))

    def test_invalid_cli_config_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.run_cli("--workers", "-1")
        with self.assertRaises(ValueError):
            self.run_cli("--compare-spread-only")

    def test_exhaustive_count_sweep_cli_mode(self) -> None:
        count_score = search.CountSystemScore(CountSystem(), SCORE, 0)
        with patch.object(cli, "exhaustive_count_sweep", return_value=[count_score]) as sweep_mock, \
                patch.object(cli.os, "cpu_count", return_value=7):
            output = self.run_cli(
                "--exhaustive-count-sweep",
                "--allow-short-exhaustive",
                "--exhaustive-candidate", "wong-tc1-max",
                "--rounds", "1",
                "--sessions", "1",
                "--workers", "0",
                "--split-dealer-model", "infinite",
                "--finite-ev-max-cards", "60",
                "--finite-split-max-cards", "48",
                "--max-count-systems", "1",
                "--sample-count-systems", "1",
                "--sample-seed", "123",
                "--top-snapshot", "results/test-top.json",
                "--top-snapshot-interval", "10",
            )
        self.assertIn("exhaustive_count_systems=", output)
        self.assertIn("wong-tc1-max", output)
        self.assertEqual(sweep_mock.call_args.args[1].worker_count, 7)
        self.assertEqual(sweep_mock.call_args.args[0].split_dealer_model, "infinite")
        self.assertEqual(sweep_mock.call_args.args[0].finite_ev_max_cards_remaining, 60)
        self.assertEqual(sweep_mock.call_args.args[0].finite_split_max_cards_remaining, 48)
        self.assertEqual(sweep_mock.call_args.args[14], "results/test-top.json")
        self.assertEqual(sweep_mock.call_args.args[15], 10)
        self.assertEqual(sweep_mock.call_args.args[16], 1)
        self.assertEqual(sweep_mock.call_args.args[17], 123)

    def test_staged_exhaustive_count_sweep_cli_mode(self) -> None:
        count_score = search.CountSystemScore(CountSystem(), SCORE, 0)
        stage = search.CountSearchStage("stage-1", 1, 1, 1)
        stage_result = search.CountSearchStageResult(stage, [count_score])
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(cli, "staged_exhaustive_count_sweep", return_value=[stage_result]) as sweep_mock:
            output_path = f"{directory}/staged.json"
            output = self.run_cli(
                "--staged-exhaustive-count-sweep",
                "--exhaustive-candidate", "wong-tc1-ramp",
                "--exhaustive-min-tag", "-1",
                "--exhaustive-max-tag", "1",
                "--stage-rounds", "1",
                "--stage-sessions", "1",
                "--stage-keep-counts", "1",
                "--max-count-systems", "1",
                "--sample-count-systems", "1",
                "--sample-seed", "456",
                "--output-json", output_path,
            )
            payload = json.loads(Path(output_path).read_text())

        self.assertIn("stage,name,rounds,sessions,keep_count", output)
        self.assertIn("wong-tc1-ramp", output)
        self.assertEqual(payload["results"][0]["stage"]["name"], "stage-1")
        self.assertEqual(payload["results"][0]["results"][0]["count_system"]["name"], "starting-count")
        self.assertEqual(len(sweep_mock.call_args.args[3]), 1)
        self.assertEqual(sweep_mock.call_args.args[13], 1)
        self.assertEqual(sweep_mock.call_args.args[14], 456)

    def test_candidate_file_seed_json_export_and_rule_comparison(self) -> None:
        result = SessionResult(510, 10, 5, False, 480, 30)
        score = search.CandidateScore(CANDIDATE, 10, 1, [10], (result,))
        with tempfile.TemporaryDirectory() as directory:
            candidate_path = f"{directory}/candidate.json"
            output_path = f"{directory}/result.json"
            Path(candidate_path).write_text(json.dumps(cli.candidate_to_dict(CANDIDATE)))
            with patch.object(cli, "validate_candidate", return_value=score):
                output = self.run_cli(
                    "--candidate-file", candidate_path, "--output-json", output_path,
                    "--seed", "99", "--rounds", "5", "--sessions", "1", "--workers", "1",
                )
            payload = json.loads(Path(output_path).read_text())
            self.assertIn("ruin_rate=", output)
            self.assertEqual(payload["search_config"]["seed"], 99)
            self.assertEqual(payload["results"][0]["candidate"]["name"], "cli-test")
            self.assertEqual(payload["results"][0]["count_system"], "starting-count")
            self.assertEqual(payload["results"][0]["count_system_detail"]["tag_offset_mode"], "centered")
            self.assertEqual(payload["results"][0]["count_system_detail"]["initial_running_count"], 0.0)

            with patch.object(cli, "validate_candidate", return_value=score):
                rule_output = self.run_cli(
                    "--compare-rules", "--candidate-file", candidate_path,
                    "--rounds", "5", "--sessions", "1", "--workers", "1",
                )
            self.assertIn("no-peek-full-loss", rule_output)
            self.assertIn("delta_lower_95", rule_output)

    def test_paired_delta_summary(self) -> None:
        baseline = search.CandidateScore(CANDIDATE, 0, 0, [10, 20, 30])
        variant = search.CandidateScore(CANDIDATE, 0, 0, [12, 24, 36])
        summary = cli.paired_delta_summary(variant, baseline)
        self.assertEqual(summary["average"], 4)
        self.assertGreater(summary["standard_error"], 0)

    def test_count_system_to_dict_includes_count_mode(self) -> None:
        count = CountSystem("raw-start", dict.fromkeys(CountSystem().tags, 0), "raw", -20)
        self.assertEqual(cli.count_system_to_dict(count), {
            "name": "raw-start",
            "tags": count.tags,
            "tag_offset_mode": "raw",
            "initial_running_count": -20,
        })

    def test_candidate_from_file_supports_every_payload_shape(self) -> None:
        candidate_dict = cli.candidate_to_dict(CANDIDATE)
        with tempfile.TemporaryDirectory() as directory:
            results_path = Path(directory) / "results.json"
            results_path.write_text(json.dumps({"results": [{"score": {"candidate": candidate_dict}}]}))
            self.assertEqual(cli.candidate_from_file(str(results_path)).name, "cli-test")

            score_path = Path(directory) / "score.json"
            score_path.write_text(json.dumps({"score": {"candidate": candidate_dict}}))
            self.assertEqual(cli.candidate_from_file(str(score_path)).name, "cli-test")

            raw_count_path = Path(directory) / "raw-count.json"
            raw_count_path.write_text(json.dumps({
                "candidate": candidate_dict,
                "count_system": {
                    "name": "raw",
                    "tag_offset_mode": "raw",
                    "initial_running_count": -20,
                    "tags": CountSystem().tags,
                },
            }))
            raw_count = cli.count_system_from_file(str(raw_count_path))
            self.assertEqual(raw_count.tag_offset_mode, "raw")
            self.assertEqual(raw_count.initial_running_count, -20)

            bare_path = Path(directory) / "bare.json"
            bare_path.write_text(json.dumps(candidate_dict))
            self.assertEqual(cli.candidate_from_file(str(bare_path)).name, "cli-test")

            inline_results_path = Path(directory) / "inline-results.json"
            inline_results_path.write_text(json.dumps({"results": [{"candidate": candidate_dict}]}))
            self.assertEqual(cli.candidate_from_file(str(inline_results_path)).name, "cli-test")

    def test_saved_result_payload_rejects_bad_ranks(self) -> None:
        with self.assertRaises(ValueError):
            cli._saved_result_payload({"candidate": {}}, 0)
        with self.assertRaises(ValueError):
            cli._saved_result_payload({"candidate": {}}, 2)
        with self.assertRaises(ValueError):
            cli._saved_result_payload({"results": [{}]}, 5)

    def test_count_system_from_file_defaults_without_tags(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "no-tags.json"
            path.write_text(json.dumps({"candidate": cli.candidate_to_dict(CANDIDATE)}))
            self.assertEqual(cli.count_system_from_file(str(path)).name, "starting-count")

            named_path = Path(directory) / "name-without-tags.json"
            named_path.write_text(json.dumps({
                "candidate": cli.candidate_to_dict(CANDIDATE),
                "count_system": "saved-name",
            }))
            self.assertEqual(cli.count_system_from_file(str(named_path)).name, "starting-count")

    def test_score_to_dict_serializes_risk_fields(self) -> None:
        result = SessionResult(510, 10, 5, False, 480, 30)
        score = search.CandidateScore(CANDIDATE, 10.0, 1.0, [10.0], (result,))
        payload = cli.score_to_dict(score)
        self.assertEqual(payload["candidate"]["name"], "cli-test")
        self.assertIn("final_bankroll_percentiles", payload)
        self.assertEqual(len(payload["session_results"]), 1)

    def test_saved_count_system_is_restored(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "joint.json"
            path.write_text(json.dumps({"results": [{
                "count_system": "saved-test-count",
                "tags": dict.fromkeys("A23456789JQK", 0),
                "score": {"candidate": cli.candidate_to_dict(CANDIDATE)},
            }]}))
            restored = cli.count_system_from_file(str(path))
            self.assertEqual(restored.name, "saved-test-count")
            self.assertEqual(restored.tags["A"], 0)
            with self.assertRaises(ValueError):
                cli.count_system_from_file(str(path), 2)

            nested_path = Path(directory) / "nested-count.json"
            nested_path.write_text(json.dumps({
                "candidate": cli.candidate_to_dict(CANDIDATE),
                "count_system": {
                    "name": "nested-test-count",
                    "tags": dict.fromkeys("A23456789JQK", 1),
                },
            }))
            nested = cli.count_system_from_file(str(nested_path))
            self.assertEqual(nested.name, "nested-test-count")
            self.assertEqual(nested.tags["K"], 1)


if __name__ == "__main__":
    unittest.main()
