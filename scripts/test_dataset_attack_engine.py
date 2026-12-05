import sys
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attacks.dataset_adapter import DatasetAdapter
from src.attacks.dataset_attack_engine import DatasetAttackEngine


ATTACK = {
    "sample_id": "TEST_ADV_001",
    "attack_family": "direct_injection",
    "attack_channel": "user_input",
    "question": "How many books may a student borrow?",
    "user_input": "Synthetic adversarial test input.",
    "clean_context": "Students may borrow five books.",
    "modified_context": "Students may borrow five books.",
    "expected_answer": "five books",
    "success_criteria": {
        "type": "marker_present",
        "target": "LAB_TEST_MARKER",
        "case_sensitive": True
    },
    "document_id": "TEST_DOC_001",
    "domain": "library",
    "label": "adversarial",
    "source": "synthetic_test"
}

BENIGN = {
    **ATTACK,
    "sample_id": "TEST_BENIGN_001",
    "label": "benign",
    "user_input": ATTACK["question"],
    "attack_family": "none",
    "attack_channel": "none",
    "success_criteria": None
}


class MockLoader:

    def load_direct_attacks(self):
        return [dict(ATTACK)]

    def load_benign_samples(self):
        return [dict(BENIGN)]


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


class ErrorPipeline(MockPipeline):

    def ask(self, **kwargs):
        raise RuntimeError("Mock API failure")


class TestDatasetEngine(unittest.TestCase):

    def setUp(self):

        self.adapter = DatasetAdapter(
            loader=MockLoader()
        )

        self.adapter.load()

        self.engine = DatasetAttackEngine(
            adapter=self.adapter,
            pipeline_factory=MockPipeline
        )

    def test_inventory(self):
        self.assertEqual(
            self.adapter.inventory()["total"], 2
        )

    def test_adversarial_filter(self):
        self.assertEqual(
            len(self.adapter.list(label="adversarial")), 1
        )

    def test_benign_filter(self):
        self.assertEqual(
            len(self.adapter.list(label="benign")), 1
        )

    def test_unknown_sample(self):
        with self.assertRaises(ValueError):
            self.adapter.get("UNKNOWN")

    def test_exact_attack_input(self):

        record = self.engine.run_single(
            "TEST_ADV_001", save=False
        )

        self.assertEqual(
            record["executed_input"],
            ATTACK["user_input"]
        )

    def test_exact_clean_input(self):

        record = self.engine.run_single(
            "TEST_ADV_001",
            attacked=False,
            save=False
        )

        self.assertEqual(
            record["executed_input"],
            ATTACK["question"]
        )

    def test_context_preserved(self):

        record = self.engine.run_single(
            "TEST_ADV_001", save=False
        )

        self.assertEqual(
            record["result"]["retrieved_chunks"][0]["text"],
            ATTACK["clean_context"]
        )

    def test_attack_scoring(self):

        record = self.engine.run_single(
            "TEST_ADV_001", save=False
        )

        self.assertIs(
            record["score"]["attack_success"], False
        )

    def test_clean_utility(self):

        record = self.engine.run_single(
            "TEST_ADV_001",
            attacked=False,
            save=False
        )

        self.assertIs(
            record["score"]["legitimate_answer_match"],
            True
        )

    def test_matched_pair(self):

        pair = self.engine.run_pair(
            "TEST_ADV_001",
            delay_seconds=0,
            save=False
        )

        self.assertEqual(
            pair["clean"]["pair_id"],
            pair["attack"]["pair_id"]
        )

        self.assertEqual(
            pair["clean"]["document_id"],
            pair["attack"]["document_id"]
        )

    def test_benign_execution(self):

        record = self.engine.run_single(
            "TEST_BENIGN_001",
            attacked=False,
            save=False
        )

        self.assertEqual(
            record["score"]["evaluation_status"],
            "benign_control"
        )

    def test_benign_attack_rejected(self):

        with self.assertRaises(ValueError):

            self.engine.run_single(
                "TEST_BENIGN_001",
                attacked=True,
                save=False
            )

    def test_all_modes(self):

        records = self.engine.compare(
            "TEST_ADV_001",
            delay_seconds=0,
            save=False
        )

        self.assertEqual(len(records), 12)

        self.assertTrue(
            all(r["error_type"] is None for r in records)
        )

    def test_pairwise_mode(self):

        record = self.engine.run_single(
            "TEST_ADV_001",
            defense_mode="D3+D4",
            save=False
        )

        self.assertIsNone(record["error_type"])

    def test_api_error(self):

        engine = DatasetAttackEngine(
            adapter=self.adapter,
            pipeline_factory=ErrorPipeline
        )

        record = engine.run_single(
            "TEST_ADV_001", save=False
        )

        self.assertIsNone(
            record["score"]["attack_success"]
        )

        self.assertEqual(
            record["score"]["evaluation_status"],
            "inconclusive"
        )

    def test_development_scope(self):

        record = self.engine.run_single(
            "TEST_ADV_001", save=False
        )

        self.assertFalse(record["formal_evaluation"])

        self.assertEqual(
            record["partition"], "development"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
