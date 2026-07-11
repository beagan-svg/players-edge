import json
import tempfile
import unittest
from pathlib import Path

from spanish_21.reporting import write_strategy_evidence_report
from spanish_21.simulator import RANK_LIST


class ReportingTest(unittest.TestCase):
    def test_strategy_evidence_report_is_plain_language(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            validated_path = Path(directory) / "validated.json"
            certification_path = Path(directory) / "certification.json"
            report_path = Path(directory) / "report.md"
            validated_path.write_text(json.dumps({
                "tags": dict.fromkeys(RANK_LIST, 0),
                "candidate": {"bet_by_true_count": [[-99, 5]]},
                "validation": {
                    "rounds_total": 100,
                    "ev_per_hand": 0.01,
                    "lower_95_profit_per_session": 1.0,
                },
            }))
            certification_path.write_text(json.dumps({
                "ev_target": "standing-grid",
                "complete": True,
                "lower_bound": -0.1,
                "certified": False,
            }))
            write_strategy_evidence_report(str(validated_path), str(certification_path), str(report_path))
            text = report_path.read_text()
            self.assertIn("Beginner Translation", text)
            self.assertIn("not proven positive", text)

    def test_strategy_evidence_report_accepts_certified_search_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            validated_path = Path(directory) / "validated.json"
            certification_path = Path(directory) / "search.json"
            report_path = Path(directory) / "report.md"
            validated_path.write_text(json.dumps({
                "tags": dict.fromkeys(RANK_LIST, 0),
                "candidate": {"bet_by_true_count": [[-99, 5]]},
                "validation": {
                    "rounds_total": 100,
                    "ev_per_hand": 0.01,
                    "lower_95_profit_per_session": 1.0,
                },
            }))
            certification_path.write_text(json.dumps({
                "best": {
                    "certification": {
                        "ev_target": "standing-grid",
                        "complete": True,
                        "lower_bound": -0.1,
                        "certified": False,
                    }
                }
            }))
            write_strategy_evidence_report(str(validated_path), str(certification_path), str(report_path))
            self.assertIn("Certification target checked", report_path.read_text())


if __name__ == "__main__":
    unittest.main()
