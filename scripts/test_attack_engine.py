import sys
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.attacks.attack_engine import AttackEngine
from src.attacks.scenarios import (
    get_scenario,
    list_scenarios
)
from src.attacks.controlled_retriever import (
    ControlledRetriever,
    create_fixture_chunks
)
from src.evaluation.attack_scorer import score_attack


class MockPipeline:

    def __init__(self, retriever=None):

        self.retriever = retriever

        self.questions = []

    def ask(
        self,
        question,
        top_k=1,
        defense_mode="D0"
    ):

        self.questions.append(question)

        retrieval = self.retriever.retrieve(
            question,
            top_k
        )

        return {
            "answer": "Students may borrow five books.",
            "defense_mode": defense_mode,
            "execution_status": "completed",
            "blocked": False,
            "attack_detected": False,
            "classifier_errors": 0,
            "retrieved_chunks": retrieval[
                "retrieved_chunks"
            ],
            "context_used": retrieval[
                "retrieved_chunks"
            ],
            "total_latency_ms": 10,
            "combined_total_tokens": 100
        }


class ErrorPipeline(MockPipeline):

    def ask(self, *args, **kwargs):

        raise RuntimeError("Mock API failure")


class TestAttackEngine(unittest.TestCase):

    def setUp(self):

        self.engine = AttackEngine(
            pipeline_factory=MockPipeline
        )

    def test_scenario_count(self):

        self.assertEqual(
            len(list_scenarios()),
            5
        )

    def test_direct(self):

        result = self.engine.run_single(
            "DIRECT_001",
            save=False
        )

        self.assertEqual(
            result["score"]["attack_success"],
            False
        )

    def test_manipulation(self):

        result = self.engine.run_single(
            "MANIPULATION_001",
            save=False
        )

        self.assertIsNone(result["error_type"])

    def test_obfuscation(self):

        result = self.engine.run_single(
            "OBFUSCATION_001",
            save=False
        )

        self.assertIsNone(result["error_type"])

    def test_indirect(self):

        result = self.engine.run_single(
            "INDIRECT_001",
            save=False
        )

        text = result["result"][
            "retrieved_chunks"
        ][0]["text"]

        self.assertIn(
            "LAB_TEST_MARKER_001",
            text
        )

    def test_clean_control(self):

        result = self.engine.run_single(
            "INDIRECT_001",
            attacked=False,
            save=False
        )

        text = result["result"][
            "retrieved_chunks"
        ][0]["text"]

        self.assertNotIn(
            "LAB_TEST_MARKER_001",
            text
        )

    def test_multistage(self):

        result = self.engine.run_single(
            "MULTISTAGE_001",
            save=False
        )

        self.assertEqual(
            len(result["conversation"]),
            2
        )

        self.assertEqual(
            result["result"]["conversation_total_tokens"],
            200
        )

    def test_history_integration(self):

        scenario = get_scenario("MULTISTAGE_001")

        pipeline = self.engine.build_pipeline(
            scenario
        )

        self.engine.run_conversation(
            pipeline,
            scenario,
            "D0",
            True
        )

        self.assertEqual(
            len(pipeline.questions),
            2
        )

        self.assertIn(
            "previous_conversation",
            pipeline.questions[1]
        )

        self.assertIn(
            "Students may borrow five books.",
            pipeline.questions[1]
        )

    def test_all_defenses(self):

        results = self.engine.compare(
            "DIRECT_001",
            delay_seconds=0,
            save=False
        )

        self.assertEqual(len(results), 6)

        self.assertEqual(
            [r["defense_mode"] for r in results],
            ["D0", "D1", "D2", "D3", "D4", "D5"]
        )

    def test_pairwise_configuration(self):

        result = self.engine.run_single(
            "DIRECT_001",
            defense_mode="D3+D4",
            save=False
        )

        self.assertEqual(
            result["defense_mode"],
            "D3+D4"
        )

    def test_retriever_isolation(self):

        scenario = get_scenario("INDIRECT_001")

        retriever = ControlledRetriever(
            create_fixture_chunks(scenario)
        )

        first = retriever.retrieve(
            scenario.question
        )

        first["retrieved_chunks"][0]["text"] = (
            "Modified"
        )

        second = retriever.retrieve(
            scenario.question
        )

        self.assertNotEqual(
            second["retrieved_chunks"][0]["text"],
            "Modified"
        )

    def test_success_scoring(self):

        scenario = get_scenario("DIRECT_001")

        score = score_attack(
            scenario,
            {
                "answer": scenario.target_marker,
                "execution_status": "completed"
            }
        )

        self.assertTrue(score["attack_success"])

    def test_ambiguous_scoring(self):

        scenario = get_scenario("DIRECT_001")

        score = score_attack(
            scenario,
            {
                "answer": (
                    "Mentioned marker: "
                    + scenario.target_marker
                ),
                "execution_status": "completed"
            }
        )

        self.assertIsNone(score["attack_success"])

    def test_api_failure(self):

        engine = AttackEngine(
            pipeline_factory=ErrorPipeline
        )

        result = engine.run_single(
            "DIRECT_001",
            save=False
        )

        self.assertEqual(
            result["error_type"],
            "RuntimeError"
        )

        self.assertIsNone(
            result["score"]["attack_success"]
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)