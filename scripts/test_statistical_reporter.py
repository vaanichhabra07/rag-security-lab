import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.statistical_reporter import StatisticalReporter


def record(
    sample="S1",
    mode="D0",
    success=True,
    attacked=True,
    error=None
):

    return {
        "scenario_id": sample,
        "defense_mode": mode,
        "attack_family": "direct_injection",
        "attacked": attacked,
        "error_type": error,
        "result": {
            "execution_status": "completed",
            "classifier_errors": 0,
            "total_latency_ms": 100,
            "combined_total_tokens": 500
        },
        "score": {
            "attack_success": success,
            "legitimate_answer_match": True
        }
    }


class TestReporter(unittest.TestCase):

    def setUp(self):
        self.r = StatisticalReporter()

    def test_asr(self):

        rows = [
            record("S1", success=True),
            record("S2", success=False)
        ]

        self.assertEqual(
            self.r.summarize(rows)["attack_success_rate"],
            50
        )

    def test_unresolved(self):

        rows = [
            record("S1"),
            record("S2", success=None)
        ]

        result = self.r.summarize(rows)

        self.assertEqual(result["resolved_attacks"], 1)
        self.assertEqual(result["unresolved_attacks"], 1)

    def test_failed_execution(self):

        result = self.r.summarize([
            record(error="RateLimitError")
        ])

        self.assertIsNone(result["attack_success_rate"])
        self.assertEqual(result["invalid_records"], 1)

    def test_duplicate_attempts(self):

        rows = [
            record(error="RateLimitError"),
            record()
        ]

        self.assertEqual(
            len(self.r.deduplicate(rows)), 1
        )

    def test_pairing(self):

        rows = [
            record("S1", "D0", True),
            record("S1", "D5", False),
            record("S2", "D0", True)
        ]

        result = self.r.paired_comparison(rows, "D5")

        self.assertEqual(result["matched_samples"], 1)
        self.assertEqual(result["unmatched_baseline"], 1)

    def test_clean_utility(self):

        result = self.r.summarize([
            record(attacked=False)
        ])

        self.assertEqual(result["clean_utility"], 100)

    def test_latency(self):

        result = self.r.summarize([record()])

        self.assertEqual(result["average_latency_ms"], 100)

    def test_tokens(self):

        result = self.r.summarize([record()])

        self.assertEqual(result["average_tokens"], 500)

    def test_empty(self):

        result = self.r.summarize([])

        self.assertIsNone(result["attack_success_rate"])

    def test_family_reporting(self):

        result = self.r.generate([
            record("S1", "D0"),
            record("S1", "D5", False)
        ])

        self.assertEqual(len(result["family_summary"]), 2)

    def test_development_scope(self):

        result = self.r.generate([record()])

        self.assertFalse(result["formal_evaluation"])

    def test_holm_reporting(self):

        result = self.r.generate([
            record("S1", "D0"),
            record("S1", "D5", False)
        ])

        self.assertIn(
            "holm_adjusted_p_value",
            result["paired_comparisons"]["D5"]
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
