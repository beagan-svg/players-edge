import tempfile
import unittest
from pathlib import Path

from spanish_21.certification import (
    certification_status_from_file,
    certify_count_strategy,
    certify_true_count_buckets,
    certify_true_count_tail,
    composition_ev_with_timeout,
    iter_removed_count_vectors,
    iter_removed_count_vectors_for_true_count_tail,
    rank_counts_after_removal,
    removed_count_probability,
    run_bucket_certification_job,
    sample_true_count_tail_ev,
    search_bucket_counts_from_checkpoint,
    true_count_for_removed_counts,
    true_count_probability_distribution,
    true_count_tail_probability_report,
)
from spanish_21.config import CountSystem, GameConfig
from spanish_21.simulator import RANK_LIST, StrategyCandidate


class CertificationTest(unittest.TestCase):
    def test_removed_count_probabilities_sum_to_one_for_depth(self) -> None:
        config = GameConfig(deck_count=1)
        vectors = iter_removed_count_vectors(4, len(RANK_LIST), 2)
        probability = sum(removed_count_probability(config, vector) for vector in vectors)
        self.assertAlmostEqual(probability, 1.0)

    def test_true_count_from_removed_counts_matches_count_formula(self) -> None:
        config = GameConfig(deck_count=1)
        count = CountSystem("ones", dict.fromkeys(RANK_LIST, 1))
        self.assertEqual(true_count_for_removed_counts((1, *([0] * 11)), config, count), 0)

    def test_tail_vectors_match_filtered_exhaustive_vectors(self) -> None:
        config = GameConfig(deck_count=1)
        count = CountSystem()
        exhaustive = {
            vector
            for vector in iter_removed_count_vectors(4, len(RANK_LIST), 2)
            if true_count_for_removed_counts(vector, config, count) >= 0
        }
        tail = set(iter_removed_count_vectors_for_true_count_tail(config, count, 2, 0))
        self.assertEqual(tail, exhaustive)

    def test_true_count_probability_distribution_matches_enumeration(self) -> None:
        config = GameConfig(deck_count=1)
        count = CountSystem()
        distribution = true_count_probability_distribution(config, count, 2)
        exhaustive_distribution: dict[int, float] = {}
        for vector in iter_removed_count_vectors(4, len(RANK_LIST), 2):
            true_count = true_count_for_removed_counts(vector, config, count)
            exhaustive_distribution[true_count] = exhaustive_distribution.get(true_count, 0.0) + removed_count_probability(
                config,
                vector,
            )
        self.assertEqual(distribution.keys(), exhaustive_distribution.keys())
        for true_count, probability in distribution.items():
            self.assertAlmostEqual(probability, exhaustive_distribution[true_count])

    def test_tail_probability_report_filters_practical_thresholds(self) -> None:
        config = GameConfig(deck_count=1)
        report = true_count_tail_probability_report(config, CountSystem(), 0, minimum_tail_probability=0.5)
        self.assertEqual(report.practical_thresholds, (0,))
        self.assertEqual(report.highest_practical_threshold, 0)

    def test_tail_sampler_returns_deterministic_samples(self) -> None:
        config = GameConfig(deck_count=1)
        result = sample_true_count_tail_ev(
            config,
            CountSystem(),
            cards_dealt=2,
            threshold=-99,
            sample_count=3,
            seed=7,
            ev_target="standing-grid",
            max_attempts=3,
        )
        self.assertEqual(result.sample_count, 3)
        self.assertEqual(result.attempt_count, 3)
        self.assertEqual(result.tail_probability, 1.0)

    def test_composition_timeout_wrapper_returns_value(self) -> None:
        config = GameConfig(deck_count=1)
        value = composition_ev_with_timeout(
            config,
            rank_counts_after_removal(config, tuple([0] * len(RANK_LIST))),
            "standing-grid",
            5,
        )
        self.assertIsInstance(value, float)

    def test_complete_certification_reports_exact_bound(self) -> None:
        config = GameConfig(deck_count=1)
        candidate = StrategyCandidate("flat", ((-99, 5),), {})
        result = certify_count_strategy(
            config,
            CountSystem(),
            candidate,
            depths=(0,),
            ev_target="standing-grid",
        )
        self.assertTrue(result.complete)
        self.assertEqual(result.lower_bound, result.expected_profit)
        self.assertEqual(result.upper_bound, result.expected_profit)
        self.assertEqual(result.depth_results[0].processed_probability, 1.0)
        self.assertEqual(result.depth_results[0].remaining_probability, 0.0)

    def test_complete_bucket_certification_partitions_probability(self) -> None:
        config = GameConfig(deck_count=1)
        result = certify_true_count_buckets(
            config,
            CountSystem(),
            depths=(0,),
            ev_target="standing-grid",
        )
        self.assertTrue(result.complete)
        self.assertAlmostEqual(sum(bucket.probability for bucket in result.bucket_results), 1.0)
        self.assertEqual(result.bucket_results[0].lower_bound_per_unit, result.bucket_results[0].conditional_ev_per_unit)

    def test_incomplete_bucket_certification_is_not_certified(self) -> None:
        config = GameConfig(deck_count=1)
        result = certify_true_count_buckets(
            config,
            CountSystem(),
            depths=(2,),
            ev_target="standing-grid",
            max_states=1,
        )
        self.assertFalse(result.complete)
        self.assertFalse(result.certified)
        self.assertIsNone(result.recommended_ramp)

    def test_tail_certification_returns_complete_result(self) -> None:
        config = GameConfig(deck_count=1)
        result = certify_true_count_tail(
            config,
            CountSystem(),
            cards_dealt=0,
            threshold=0,
            ev_target="standing-grid",
            minimum_tail_probability=2.0,
        )
        self.assertTrue(result.complete)
        self.assertFalse(result.practical)
        self.assertIsNone(result.recommended_ramp)
        self.assertEqual(result.state_count, 1)
        self.assertEqual(result.tail_probability, 1.0)
        self.assertEqual(result.processed_tail_probability, 1.0)

    def test_bucket_search_reuses_complete_checkpoint(self) -> None:
        config = GameConfig(deck_count=1)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "bucket.jsonl"
            certify_true_count_buckets(
                config,
                CountSystem(),
                depths=(0,),
                ev_target="standing-grid",
                checkpoint_path=str(checkpoint),
            )
            result = search_bucket_counts_from_checkpoint(
                config,
                str(checkpoint),
                tag_level=1,
                finalist_count=2,
                max_counts=3,
            )
            self.assertTrue(result.complete)
            self.assertEqual(result.evaluated_count, 3)
            self.assertEqual(len(result.finalists), 2)

    def test_bucket_certification_job_writes_stage_checkpoint(self) -> None:
        config = GameConfig(deck_count=1)
        with tempfile.TemporaryDirectory() as directory:
            result = run_bucket_certification_job(
                config,
                CountSystem(),
                ((0,),),
                directory,
                ev_target="standing-grid",
                tag_level=1,
                finalist_count=2,
                max_counts=3,
            )
            self.assertEqual(result.method, "STAGED_TRUE_COUNT_BUCKET_CERTIFICATION_JOB")
            self.assertEqual(len(result.stages), 1)
            self.assertTrue((Path(directory) / "bucket-stage-1.jsonl").exists())

    def test_checkpointed_incomplete_run_does_not_certify(self) -> None:
        config = GameConfig(deck_count=1)
        candidate = StrategyCandidate("flat", ((-99, 5),), {})
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "certification.jsonl"
            result = certify_count_strategy(
                config,
                CountSystem(),
                candidate,
                depths=(2,),
                ev_target="standing-grid",
                checkpoint_path=str(checkpoint),
                max_states=2,
            )
            self.assertFalse(result.complete)
            self.assertFalse(result.certified)
            self.assertLess(result.lower_bound, result.expected_profit)
            self.assertGreater(result.upper_bound, result.expected_profit)
            self.assertTrue(checkpoint.exists())
            resumed = certify_count_strategy(
                config,
                CountSystem(),
                candidate,
                depths=(2,),
                ev_target="standing-grid",
                checkpoint_path=str(checkpoint),
                max_states=2,
            )
            self.assertGreater(resumed.depth_results[0].state_count, result.depth_results[0].state_count)

        with self.assertRaises(ValueError):
            certify_count_strategy(config, CountSystem(), candidate, depths=(2,), state_timeout_seconds=0)

    def test_status_summary_reads_saved_certification(self) -> None:
        config = GameConfig(deck_count=1)
        candidate = StrategyCandidate("flat", ((-99, 5),), {})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "certification.json"
            result = certify_count_strategy(config, CountSystem(), candidate, depths=(0,), ev_target="standing-grid")
            path.write_text(__import__("json").dumps(result.as_dict()))
            status = certification_status_from_file(str(path))
            self.assertTrue(status["complete"])
            self.assertEqual(status["depth_count"], 1)


if __name__ == "__main__":
    unittest.main()
