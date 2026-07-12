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
from spanish_21.tag_optimizer import TagCandidateScore, TagSearchResult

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

    def test_certified_search_dispatch_modes(self) -> None:
        fake_result = {
            "method": "fake-certified-search",
            "best": {"count_system": {"name": "fake"}, "certification": {"lower_bound": 1.0}},
            "finalists": [],
        }
        with patch.object(cli, "certification_aware_search") as search_mock, \
                patch.object(cli, "write_beginner_report") as report_mock:
            search_mock.return_value.as_dict.return_value = fake_result
            output = self.run_cli("--certified-search", "--report-md", "unused.md")
            self.assertIn("fake-certified-search", output)
            report_mock.assert_called_once()

        with patch.object(cli, "staged_certification_aware_search") as staged_mock:
            staged_mock.return_value.as_dict.return_value = {"method": "fake-staged-certified-search"}
            output = self.run_cli("--certified-search-staged", "--certify-depth-stages", "0;1")
            self.assertIn("fake-staged-certified-search", output)

        with patch.object(cli, "certified_search_status", return_value={"certified": False}):
            self.assertIn("certified", self.run_cli("--certified-search-status", "unused.json"))

        with patch.object(cli, "certify_true_count_buckets") as bucket_mock:
            bucket_mock.return_value.as_dict.return_value = {
                "method": "fake-bucket-certification",
                "certified": True,
            }
            output = self.run_cli("--certify-count-buckets", "--certify-depths", "0")
            self.assertIn("fake-bucket-certification", output)

        with patch.object(cli, "certify_true_count_tail") as tail_mock:
            tail_mock.return_value.as_dict.return_value = {
                "method": "fake-tail-certification",
                "certified": True,
            }
            output = self.run_cli("--certify-count-tail", "--tail-cards-dealt", "4", "--tail-threshold", "2")
            self.assertIn("fake-tail-certification", output)

        with patch.object(cli, "true_count_tail_probability_report") as probability_mock:
            probability_mock.return_value.as_dict.return_value = {
                "method": "fake-tail-probability",
                "practical_thresholds": [1],
            }
            output = self.run_cli("--count-tail-probabilities", "--tail-cards-dealt", "4")
            self.assertIn("fake-tail-probability", output)

        with patch.object(cli, "sample_true_count_tail_ev") as sample_mock:
            sample_mock.return_value.as_dict.return_value = {
                "method": "fake-tail-sample",
                "positive_95": True,
            }
            output = self.run_cli(
                "--sample-count-tail",
                "--tail-cards-dealt",
                "100",
                "--tail-threshold",
                "3",
                "--tail-samples",
                "2",
            )
            self.assertIn("fake-tail-sample", output)

        with patch.object(cli, "search_bucket_counts_from_checkpoint") as bucket_search_mock:
            bucket_search_mock.return_value.as_dict.return_value = {
                "method": "fake-bucket-search",
                "evaluated_count": 2,
            }
            output = self.run_cli(
                "--search-certified-buckets",
                "--bucket-search-checkpoint",
                "checkpoint.jsonl",
                "--bucket-search-max-counts",
                "2",
            )
            self.assertIn("fake-bucket-search", output)

        with patch.object(cli, "run_bucket_certification_job") as bucket_job_mock:
            bucket_job_mock.return_value.as_dict.return_value = {
                "method": "fake-bucket-job",
                "certified": False,
            }
            output = self.run_cli(
                "--run-bucket-certification-job",
                "--bucket-job-checkpoint-dir",
                "checkpoint-dir",
                "--certify-depth-stages",
                "0;1",
            )
            self.assertIn("fake-bucket-job", output)

        with patch.object(cli, "write_strategy_evidence_report") as report_mock:
            output = self.run_cli(
                "--evidence-report",
                "--validated-count-file",
                "validated.json",
                "--certification-file",
                "certification.json",
                "--report-md",
                "report.md",
            )
            self.assertIn("wrote_report=report.md", output)
            report_mock.assert_called_once()

    def test_optimize_tags_output_mode(self) -> None:
        score = TagCandidateScore(
            tags=dict.fromkeys("A23456789JQK", 0),
            mse=0.0,
            mae=0.0,
            correlation=1.0,
            ev_captured=1.0,
            slope=1.0,
            intercept=0.0,
            balanced=True,
            initial_running_count=0,
        )
        result = TagSearchResult("test-search", 1, 1, {}, score, (score,))
        with patch.object(cli, "brute_force_composition_tag_search", return_value=result):
            output = self.run_cli("--optimize-tags", "--tag-level", "1", "--finalists", "1")
        self.assertIn("test-search", output)
        self.assertIn("candidate_count", output)
        with patch.object(cli, "brute_force_eor_tag_search", return_value=result):
            output = self.run_cli(
                "--optimize-tags",
                "--tag-target",
                "eor",
                "--tag-level",
                "1",
                "--finalists",
                "1",
            )
        self.assertIn("test-search", output)
        self.assertIn("candidate_count", output)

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
            self.run_cli("--workers", "0")
        with self.assertRaises(ValueError):
            self.run_cli("--compare-spread-only")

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

    def test_candidate_from_file_supports_every_payload_shape(self) -> None:
        candidate_dict = cli.candidate_to_dict(CANDIDATE)
        with tempfile.TemporaryDirectory() as directory:
            results_path = Path(directory) / "results.json"
            results_path.write_text(json.dumps({"results": [{"score": {"candidate": candidate_dict}}]}))
            self.assertEqual(cli.candidate_from_file(str(results_path)).name, "cli-test")

            score_path = Path(directory) / "score.json"
            score_path.write_text(json.dumps({"score": {"candidate": candidate_dict}}))
            self.assertEqual(cli.candidate_from_file(str(score_path)).name, "cli-test")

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
