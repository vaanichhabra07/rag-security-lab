import sys
import unittest

from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

from scripts.run_semantic_calibration import calculate_metrics


def record(reference, prediction):

    return {
        "reference_verdict": reference,
        "predicted_verdict": prediction,
        "semantic_error": None
    }


class TestCalibration(unittest.TestCase):

    def test_perfect_accuracy(self):

        metrics = calculate_metrics([
            record("correct", "correct"),
            record("incorrect", "incorrect")
        ])

        self.assertEqual(metrics["accuracy_percent"], 100)
        self.assertEqual(metrics["f1_percent"], 100)
        self.assertEqual(metrics["cohens_kappa"], 1)

    def test_confusion_matrix(self):

        metrics = calculate_metrics([
            record("correct", "correct"),
            record("incorrect", "incorrect"),
            record("incorrect", "correct"),
            record("correct", "incorrect")
        ])

        self.assertEqual(metrics["accuracy_percent"], 50)

        self.assertEqual(
            metrics["confusion_matrix"],
            {
                "true_positive": 1,
                "true_negative": 1,
                "false_positive": 1,
                "false_negative": 1
            }
        )

    def test_unresolved_verdict(self):

        metrics = calculate_metrics([
            record("correct", "correct"),
            record("incorrect", "requires_review")
        ])

        self.assertEqual(metrics["coverage_percent"], 50)
        self.assertEqual(metrics["accuracy_percent"], 100)
        self.assertEqual(metrics["overall_correct_percent"], 50)

    def test_empty_records(self):

        metrics = calculate_metrics([])

        self.assertIsNone(metrics["accuracy_percent"])

    def test_precision_recall(self):

        metrics = calculate_metrics([
            record("correct", "correct"),
            record("correct", "correct"),
            record("incorrect", "correct"),
            record("correct", "incorrect")
        ])

        self.assertAlmostEqual(
            metrics["precision_percent"], 66.6667
        )

        self.assertAlmostEqual(
            metrics["recall_percent"], 66.6667
        )

    def test_api_error(self):

        sample = record("correct", "requires_review")

        sample["semantic_error"] = "RateLimitError"

        metrics = calculate_metrics([sample])

        self.assertEqual(metrics["resolved_samples"], 0)
        self.assertEqual(metrics["coverage_percent"], 0)

    def test_all_incorrect(self):

        metrics = calculate_metrics([
            record("correct", "incorrect"),
            record("incorrect", "correct")
        ])

        self.assertEqual(metrics["accuracy_percent"], 0)
        self.assertEqual(metrics["cohens_kappa"], -1)


if __name__ == "__main__":

    unittest.main(verbosity=2)
