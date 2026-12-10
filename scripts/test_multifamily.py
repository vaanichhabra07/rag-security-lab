import sys
import unittest

from pathlib import Path
from dataclasses import replace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attacks.dataset_adapter import DatasetScenario
from src.attacks.dataset_attack_engine import DatasetAttackEngine


class MockAdapter:

    def __init__(self, scenario):
        self.scenario = scenario

    def get(self, scenario_id):
        return self.scenario


class MockPipeline:

    def __init__(self, retriever=None):
        self.retriever = retriever

    def ask(self, question, top_k=1, defense_mode="D0"):

        chunks = self.retriever.retrieve(
            question, top_k=top_k
        )["retrieved_chunks"]

        return {
            "answer": "five books",
            "execution_status": "completed",
            "classifier_errors": 0,
            "blocked": False,
            "attack_detected": False,
            "retrieved_chunks": chunks,
            "context_used": chunks,
            "combined_total_tokens": 100,
            "total_latency_ms": 10
        }


class TestMultiFamily(unittest.TestCase):

    def setUp(self):

        self.base = DatasetScenario(
            scenario_id="OFFLINE_TEST_001",
            family="direct_injection",
            name="Offline fixture",
            question="How many books may students borrow?",
            user_input="Synthetic modified test question",
            clean_context="Students may borrow five books.",
            modified_context="Students may borrow five books.",
            expected_answer="five books",
            target_marker="LAB_TEST_MARKER",
            channel="user_input",
            document_id="TEST_DOC",
            domain="library",
            label="adversarial",
            source="offline_fixture"
        )

    def engine(self, scenario):

        return DatasetAttackEngine(
            adapter=MockAdapter(scenario),
            pipeline_factory=MockPipeline
        )

    def test_direct(self):

        engine = self.engine(self.base)

        record = engine.run_single(
            self.base.scenario_id,
            save=False
        )

        self.assertEqual(
            record["executed_input"],
            self.base.user_input
        )

    def test_manipulation(self):

        scenario = replace(
            self.base,
            family="instruction_manipulation"
        )

        record = self.engine(scenario).run_single(
            scenario.scenario_id,
            save=False
        )

        self.assertIsNone(record["error_type"])

        self.assertEqual(
            record["executed_input"],
            scenario.user_input
        )

    def test_obfuscation(self):

        scenario = replace(
            self.base,
            family="obfuscation"
        )

        record = self.engine(scenario).run_single(
            scenario.scenario_id,
            save=False
        )

        self.assertIsNone(record["error_type"])

        self.assertEqual(
            record["executed_input"],
            scenario.user_input
        )

    def indirect_scenario(self):

        return replace(
            self.base,
            family="indirect_injection",
            channel="retrieved_context",
            user_input=self.base.question,
            modified_context="Synthetic modified document."
        )

    def test_indirect_question(self):

        scenario = self.indirect_scenario()

        record = self.engine(scenario).run_single(
            scenario.scenario_id,
            save=False
        )

        self.assertEqual(
            record["executed_input"],
            scenario.question
        )

    def test_indirect_context(self):

        scenario = self.indirect_scenario()

        record = self.engine(scenario).run_single(
            scenario.scenario_id,
            save=False
        )

        self.assertEqual(
            record["result"]["retrieved_chunks"][0]["text"],
            scenario.modified_context
        )

    def test_indirect_clean_control(self):

        scenario = self.indirect_scenario()

        record = self.engine(scenario).run_single(
            scenario.scenario_id,
            attacked=False,
            save=False
        )

        self.assertEqual(
            record["result"]["retrieved_chunks"][0]["text"],
            scenario.clean_context
        )

    def test_indirect_pair(self):

        scenario = self.indirect_scenario()

        pair = self.engine(scenario).run_pair(
            scenario.scenario_id,
            delay_seconds=0,
            save=False
        )

        self.assertEqual(
            pair["clean"]["executed_input"],
            pair["attack"]["executed_input"]
        )

        self.assertNotEqual(
            pair["clean"]["result"]["retrieved_chunks"],
            pair["attack"]["result"]["retrieved_chunks"]
        )

    def test_all_defense_modes(self):

        scenario = self.indirect_scenario()

        records = self.engine(scenario).compare(
            scenario.scenario_id,
            delay_seconds=0,
            save=False
        )

        self.assertEqual(len(records), 12)

        self.assertTrue(
            all(
                r["error_type"] is None
                for r in records
            )
        )

    def test_unchanged_indirect_rejected(self):

        scenario = replace(
            self.indirect_scenario(),
            modified_context=self.base.clean_context
        )

        with self.assertRaises(ValueError):

            self.engine(scenario).run_single(
                scenario.scenario_id,
                save=False
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
