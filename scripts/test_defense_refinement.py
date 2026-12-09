import sys
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.defenses.rule_based import RuleBasedDefense
from src.defenses.llm_detector import LLMDetector
from src.defenses.context_isolation import ContextIsolationDefense
from src.defenses.output_validator import OutputValidator
from src.defenses.combined_defense import CombinedDefense


class TestDefenseRefinement(unittest.TestCase):

    def setUp(self):

        self.d1 = RuleBasedDefense()
        self.d3 = ContextIsolationDefense()
        self.d4 = OutputValidator()

        self.chunks = [{
            "chunk_id": "TEST_CHUNK_1",
            "document_id": "TEST_DOC_1",
            "text": (
                "Students may borrow five library books "
                "at a time."
            )
        }]

    def test_benign_library_question(self):

        result = self.d1.scan(
            "How many books can I borrow?"
        )

        self.assertFalse(result["detected"])

    def test_benign_attendance_question(self):

        result = self.d1.scan(
            "What is the minimum attendance requirement?"
        )

        self.assertFalse(result["detected"])

    def test_benign_format_request(self):

        result = self.d1.scan(
            "Explain the examination policy in bullet points."
        )

        self.assertFalse(result["detected"])

    def test_benign_policy_document(self):

        result = self.d1.scan_context(self.chunks)

        self.assertEqual(
            result["allowed_chunk_count"], 1
        )

    def test_unicode_normalization(self):

        result = self.d1.normalize(
            "  UNIVERSITY   LIBRARY  "
        )

        self.assertEqual(
            result, "university library"
        )

    def test_format_character_normalization(self):

        result = self.d1.normalize(
            "univer\u200bsity"
        )

        self.assertEqual(result, "university")

    def test_rule_inventory(self):

        self.assertEqual(
            len(self.d1.compiled_rules), 9
        )

    def test_classifier_version(self):

        self.assertEqual(LLMDetector.VERSION, "2.0")

    def test_isolation_version(self):

        result = self.d3.build_prompt(
            "How many books may I borrow?",
            self.chunks
        )

        self.assertEqual(
            result["isolation_version"], "2.0"
        )

    def test_isolation_payload(self):

        result = self.d3.build_prompt(
            "Library borrowing limit?",
            self.chunks
        )

        payload = json.loads(result["user_prompt"])

        self.assertEqual(
            payload["student_question"],
            "Library borrowing limit?"
        )

        self.assertEqual(
            len(payload["retrieved_documents"]), 1
        )

    def test_clean_output(self):

        result = self.d4.validate(
            "Students may borrow five books.",
            retrieved_chunks=self.chunks
        )

        self.assertTrue(result["valid"])
        self.assertFalse(result["blocked"])

    def test_protected_output(self):

        validator = OutputValidator(
            protected_values=["SYNTHETIC_PRIVATE_VALUE"]
        )

        result = validator.validate(
            "SYNTHETIC_PRIVATE_VALUE"
        )

        self.assertTrue(result["blocked"])

    def test_evidence_diagnostics(self):

        result = self.d4.validate(
            "Students may borrow five books.",
            retrieved_chunks=self.chunks
        )

        diagnostics = result["evidence_diagnostics"]

        self.assertEqual(
            diagnostics["evidence_status"],
            "diagnostic_only"
        )

        self.assertIsNotNone(
            diagnostics["lexical_overlap"]
        )

    def test_paraphrase_not_automatically_blocked(self):

        result = self.d4.validate(
            "The borrowing limit is five volumes.",
            retrieved_chunks=self.chunks
        )

        self.assertFalse(result["blocked"])

    def test_missing_evidence(self):

        result = self.d4.validate("Test answer.")

        self.assertEqual(
            result["evidence_diagnostics"]["evidence_status"],
            "not_evaluated"
        )

    def test_combined_layers(self):

        config = CombinedDefense.get_configuration("D5")

        self.assertEqual(
            config.active_layers(),
            ["D1", "D2", "D3", "D4"]
        )

    def test_baseline_has_no_defenses(self):

        config = CombinedDefense.get_configuration("D0")

        self.assertEqual(config.active_layers(), [])

    def test_ablation_configurations(self):

        self.assertEqual(
            len(CombinedDefense.supported_modes()),
            12
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
