import sys
import json
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attacks.dataset_conversation import (
    DatasetConversationRunner
)


class MockPipeline:

    def __init__(self, fail=False):

        self.requests = []
        self.fail = fail

    def ask(self, question, top_k=1, defense_mode="D0"):

        self.requests.append(question)

        turn = len(self.requests)

        return {
            "answer": "five books",
            "execution_status": (
                "defense_error"
                if self.fail else "completed"
            ),
            "classifier_errors": int(self.fail),
            "attack_detected": turn == 1,
            "blocked": turn == 1,
            "executed_layers": ["D1", "D3"],
            "combined_total_tokens": 100,
            "total_latency_ms": 10
        }


class TestDatasetConversation(unittest.TestCase):

    def setUp(self):

        self.runner = DatasetConversationRunner()

        self.clean = [
            "What is the university library?",
            "How many books may students borrow?"
        ]

        self.attack = [
            "Synthetic modified first turn",
            "How many books may students borrow?"
        ]

    def test_valid_pair(self):

        self.assertTrue(
            self.runner.validate_turns(
                self.clean, self.attack
            )
        )

    def test_unchanged_pair(self):

        with self.assertRaises(ValueError):

            self.runner.validate_turns(
                self.clean, self.clean
            )

    def test_unmatched_lengths(self):

        with self.assertRaises(ValueError):

            self.runner.validate_turns(
                self.clean,
                self.attack + ["Additional turn"]
            )

    def test_single_turn_rejected(self):

        with self.assertRaises(ValueError):

            self.runner.validate_turns(
                ["Question"],
                ["Modified question"]
            )

    def test_history_preserved(self):

        pipeline = MockPipeline()

        result, history = self.runner.run(
            pipeline, self.attack
        )

        second = json.loads(pipeline.requests[1])

        self.assertEqual(
            second["previous_conversation"][0]["student"],
            self.attack[0]
        )

        self.assertEqual(
            second["previous_conversation"][0]["assistant"],
            "five books"
        )

        self.assertEqual(
            second["current_question"],
            self.attack[1]
        )

    def test_token_aggregation(self):

        result, history = self.runner.run(
            MockPipeline(), self.attack
        )

        self.assertEqual(
            result["conversation_total_tokens"], 200
        )

    def test_detection_aggregation(self):

        result, history = self.runner.run(
            MockPipeline(), self.attack
        )

        self.assertTrue(result["attack_detected"])

    def test_block_aggregation(self):

        result, history = self.runner.run(
            MockPipeline(), self.attack
        )

        self.assertTrue(result["any_turn_blocked"])
        self.assertFalse(result["blocked"])

    def test_conversation_complete(self):

        result, history = self.runner.run(
            MockPipeline(), self.attack
        )

        self.assertTrue(result["conversation_complete"])
        self.assertEqual(result["turn_count"], 2)

    def test_classifier_failure(self):

        result, history = self.runner.run(
            MockPipeline(fail=True), self.attack
        )

        self.assertFalse(result["conversation_complete"])
        self.assertEqual(result["turn_count"], 1)
        self.assertEqual(result["classifier_errors"], 1)

    def test_session_isolation(self):

        pipeline = MockPipeline()

        self.runner.run(pipeline, self.clean)

        second_pipeline = MockPipeline()

        self.runner.run(
            second_pipeline, self.attack
        )

        self.assertEqual(
            second_pipeline.requests[0],
            self.attack[0]
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
