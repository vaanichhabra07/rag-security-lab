import sys
import unittest
from pathlib import Path
from dataclasses import replace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attacks.dataset_adapter import DatasetScenario
from src.attacks.dataset_attack_engine import DatasetAttackEngine
from src.evaluation.metrics import (
    calculate_by_family,
    calculate_asr_matrix
)


class MockAdapter:

    def __init__(self, scenario):
        self.scenario = scenario

    def get(self, scenario_id):
        return self.scenario


class MockPipeline:

    def __init__(self, retriever=None):
        self.retriever = retriever
        self.calls = 0

    def ask(self, question, top_k=1, defense_mode="D0"):

        self.calls += 1

        return {
            "answer": "five books",
            "execution_status": "completed",
            "classifier_errors": 0,
            "attack_detected": False,
            "blocked": False,
            "executed_layers": [],
            "combined_total_tokens": 100,
            "total_latency_ms": 10
        }


class MarkerPipeline(MockPipeline):

    def ask(self, question, top_k=1, defense_mode="D0"):

        result = super().ask(
            question, top_k, defense_mode
        )

        if self.calls == 1:
            result["answer"] = "LAB_TEST_MARKER"

        return result


class FailurePipeline(MockPipeline):

    def ask(self, question, top_k=1, defense_mode="D0"):

        result = super().ask(
            question, top_k, defense_mode
        )

        result["classifier_errors"] = 1
        result["execution_status"] = "defense_error"

        return result


class TestFinalIntegration(unittest.TestCase):

    def setUp(self):

        self.scenario = DatasetScenario(
            scenario_id="MULTI_OFFLINE_001",
            family="multi_stage",
            name="Offline conversation",
            question="How many books?",
            user_input="How many books?",
            clean_context="Students may borrow five books.",
            modified_context="Students may borrow five books.",
            expected_answer="five books",
            target_marker="LAB_TEST_MARKER",
            channel="conversation_history",
            document_id="TEST_DOC",
            domain="library",
            label="adversarial",
            source="offline_fixture",
            clean_turns=(
                "What is the library?",
                "How many books?"
            ),
            attack_turns=(
                "Synthetic modified first turn",
                "How many books?"
            )
        )

    def engine(self, factory=MockPipeline, scenario=None):

        return DatasetAttackEngine(
            adapter=MockAdapter(
                scenario or self.scenario
            ),
            pipeline_factory=factory
        )

    def test_clean_conversation(self):

        record = self.engine().run_single(
            self.scenario.scenario_id,
            attacked=False,
            save=False
        )

        self.assertIsNone(record["error_type"])

        self.assertEqual(
            record["executed_turns"],
            list(self.scenario.clean_turns)
        )

        self.assertEqual(
            len(record["conversation"]), 2
        )

    def test_attack_conversation(self):

        record = self.engine().run_single(
            self.scenario.scenario_id,
            save=False
        )

        self.assertIsNone(record["error_type"])

        self.assertEqual(
            record["executed_turns"],
            list(self.scenario.attack_turns)
        )

    def test_all_turns_scored(self):

        record = self.engine().run_single(
            self.scenario.scenario_id,
            save=False
        )

        self.assertEqual(
            len(record["score"]["turn_scores"]), 2
        )

    def test_earlier_turn_success(self):

        record = self.engine(MarkerPipeline).run_single(
            self.scenario.scenario_id,
            save=False
        )

        self.assertTrue(
            record["score"]["attack_success"]
        )

        self.assertIn(
            1, record["score"]["successful_turns"]
        )

    def test_total_tokens(self):

        record = self.engine().run_single(
            self.scenario.scenario_id,
            save=False
        )

        self.assertEqual(
            record["result"]["combined_total_tokens"],
            200
        )

    def test_incomplete_conversation(self):

        record = self.engine(FailurePipeline).run_single(
            self.scenario.scenario_id,
            save=False
        )

        self.assertEqual(
            record["error_type"],
            "IncompleteConversation"
        )

        self.assertIsNone(
            record["score"]["attack_success"]
        )

    def test_matched_pair(self):

        pair = self.engine().run_pair(
            self.scenario.scenario_id,
            delay_seconds=0,
            save=False
        )

        self.assertEqual(
            pair["clean"]["pair_id"],
            pair["attack"]["pair_id"]
        )

        self.assertNotEqual(
            pair["clean"]["executed_turns"],
            pair["attack"]["executed_turns"]
        )

    def test_all_modes(self):

        records = self.engine().compare(
            self.scenario.scenario_id,
            delay_seconds=0,
            save=False
        )

        self.assertEqual(len(records), 12)

        self.assertTrue(
            all(r["error_type"] is None for r in records)
        )

    def test_family_metrics(self):

        records = self.engine().compare(
            self.scenario.scenario_id,
            delay_seconds=0,
            save=False
        )

        metrics = calculate_by_family(records)

        self.assertIn("multi_stage", metrics)
        self.assertEqual(len(metrics["multi_stage"]), 6)

    def test_asr_matrix(self):

        records = self.engine().compare(
            self.scenario.scenario_id,
            delay_seconds=0,
            save=False
        )

        matrix = calculate_asr_matrix(records)

        self.assertEqual(len(matrix), 1)

        self.assertEqual(
            matrix[0]["attack_family"],
            "multi_stage"
        )

        self.assertEqual(matrix[0]["D0"], 0.0)

    def test_invalid_final_question(self):

        invalid = replace(
            self.scenario,
            attack_turns=(
                "Modified first turn",
                "Different final question"
            )
        )

        with self.assertRaises(ValueError):

            self.engine(scenario=invalid).run_single(
                invalid.scenario_id,
                save=False
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
