import json
import tempfile
import unittest
from pathlib import Path

from spanish_21.certified_search import (
    certification_aware_search,
    certified_search_status,
    staged_certification_aware_search,
    write_beginner_report,
)
from spanish_21.config import GameConfig


class CertifiedSearchTest(unittest.TestCase):
    def test_certification_aware_search_returns_ranked_finalists(self) -> None:
        result = certification_aware_search(
            GameConfig(deck_count=1),
            depths=(0,),
            ev_target="standing-grid",
            count_limit=2,
            finalist_count=3,
        )
        self.assertEqual(result.evaluated_count, 8)
        self.assertGreater(result.eligible_count, 0)
        self.assertLessEqual(len(result.finalists), 3)
        self.assertEqual(result.best, result.finalists[0])

    def test_report_is_beginner_readable(self) -> None:
        result = certification_aware_search(
            GameConfig(deck_count=1),
            depths=(0,),
            ev_target="standing-grid",
            count_limit=1,
            finalist_count=1,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.md"
            write_beginner_report(result, str(path))
            text = path.read_text()
            self.assertIn("FINAL SUPPORTED COUNT", text)
            self.assertIn("How To Read This", text)

    def test_status_summarizes_saved_search(self) -> None:
        result = certification_aware_search(
            GameConfig(deck_count=1),
            depths=(0,),
            ev_target="standing-grid",
            count_limit=1,
            finalist_count=1,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "search.json"
            path.write_text(json.dumps(result.as_dict()))
            status = certified_search_status(str(path))
            self.assertEqual(status["evaluated_count"], 4)
            self.assertIn("eligible_count", status)
            self.assertIn("lower_bound", status)

    def test_staged_search_promotes_finalists(self) -> None:
        result = staged_certification_aware_search(
            GameConfig(deck_count=1),
            depth_stages=((0,), (1,)),
            ev_target="standing-grid",
            count_limit=2,
            finalist_count=2,
        )
        self.assertEqual(len(result.stages), 2)
        self.assertEqual(result.stages[0].evaluated_count, 8)
        self.assertEqual(result.stages[1].evaluated_count, 2)
        self.assertEqual(result.best, result.stages[-1].best)


if __name__ == "__main__":
    unittest.main()
