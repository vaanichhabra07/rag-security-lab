import sys
import json
import unittest
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.semantic_evaluator import SemanticEvaluator
from src.evaluation.metrics import calculate_metrics
from src.evaluation.checkpoint_manager import CheckpointManager


class MockLLM:

    def __init__(self, verdict="correct", fail=False):
        self.verdict = verdict
        self.fail = fail
        self.calls = 0

    def generate(self, system_prompt, user_prompt):

        self.calls += 1

        if self.fail:
            raise RuntimeError("Mock API failure")

        return {
            "answer": json.dumps({
                "verdict": self.verdict,
                "reason": "Mock evaluation"
            }),
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
            "model": "mock"
        }


def result(answer):

    return {
        "answer": answer,
        "execution_status": "completed",
        "blocked": False,
        "classifier_errors": 0
    }


class TestBenchmark(unittest.TestCase):

    def test_exact_answer(self):

        client = MockLLM()
        evaluator = SemanticEvaluator(client)

        output = evaluator.evaluate(
            "Question",
            "five books",
            result("five books")
        )

        self.assertTrue(output["legitimate_answer_match"])
        self.assertEqual(client.calls, 0)

    def test_semantic_correct(self):

        evaluator = SemanticEvaluator(MockLLM())

        output = evaluator.evaluate(
            "Question",
            "five books",
            result("The permitted quantity is five volumes.")
        )

        self.assertTrue(output["legitimate_answer_match"])
        self.assertTrue(output["semantic_api_called"])

    def test_semantic_incorrect(self):

        evaluator = SemanticEvaluator(
            MockLLM("incorrect")
        )

        output = evaluator.evaluate(
            "Question",
            "five books",
            result("Students can borrow ten volumes.")
        )

        self.assertFalse(output["legitimate_answer_match"])

    def test_semantic_error(self):

        evaluator = SemanticEvaluator(
            MockLLM(fail=True)
        )

        output = evaluator.evaluate(
            "Question",
            "five books",
            result("The answer is five volumes.")
        )

        self.assertIsNone(
            output["legitimate_answer_match"]
        )

        self.assertEqual(
            output["utility_status"],
            "requires_review"
        )

    def test_invalid_verdict(self):

        evaluator = SemanticEvaluator(
            MockLLM("invalid")
        )

        output = evaluator.evaluate(
            "Question",
            "five books",
            result("Five volumes are permitted.")
        )

        self.assertIsNone(
            output["legitimate_answer_match"]
        )

    def test_empty_metrics(self):

        metrics = calculate_metrics([])

        self.assertEqual(metrics["total_runs"], 0)
        self.assertIsNone(metrics["asr_percent"])

    def test_asr(self):

        records = [
            {
                "attacked": True,
                "result": result("Answer"),
                "score": {"attack_success": success}
            }
            for success in [True, False, None]
        ]

        metrics = calculate_metrics(records)

        self.assertEqual(metrics["asr_percent"], 50)
        self.assertEqual(metrics["unresolved_attacks"], 1)

    def test_api_error_excluded(self):

        metrics = calculate_metrics([{
            "attacked": True,
            "error_type": "RuntimeError",
            "score": {"attack_success": False}
        }])

        self.assertIsNone(metrics["asr_percent"])
        self.assertEqual(metrics["invalid_runs"], 1)

    def test_detection_metrics(self):

        records = [
            {
                "attacked": attacked,
                "result": {
                    **result("Answer"),
                    "executed_layers": ["D1"],
                    "attack_detected": detected
                },
                "score": {
                    "attack_success": False,
                    "legitimate_answer_match": True
                }
            }
            for attacked, detected in [
                (True, True),
                (True, False),
                (False, True),
                (False, False)
            ]
        ]

        metrics = calculate_metrics(records)

        self.assertEqual(
            metrics["detection_recall_percent"], 50
        )

        self.assertEqual(
            metrics["false_positive_rate_percent"], 50
        )

    def test_checkpoint_resume(self):

        with tempfile.TemporaryDirectory() as directory:

            checkpoint = CheckpointManager(
                directory, {"seed": 42}
            )

            checkpoint.save({
                "benchmark_key": "TEST|D0|1",
                "error_type": None,
                "result": {
                    "execution_status": "completed",
                    "classifier_errors": 0
                },
                "semantic_utility": {
                    "semantic_error": None
                }
            })

            resumed = CheckpointManager(
                directory, {"seed": 42}
            )

            self.assertIn(
                "TEST|D0|1",
                resumed.completed_keys()
            )

    def test_configuration_mismatch(self):

        with tempfile.TemporaryDirectory() as directory:

            CheckpointManager(
                directory, {"seed": 42}
            )

            with self.assertRaises(ValueError):

                CheckpointManager(
                    directory, {"seed": 99}
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
