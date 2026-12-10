import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.model_manager import ModelManager


class TestModelSwitching(unittest.TestCase):

    def setUp(self):
        self.manager = ModelManager()

    def test_default_model(self):
        self.assertEqual(
            self.manager.default_model,
            "gpt_oss"
        )

    def test_model_inventory(self):
        self.assertEqual(
            len(self.manager.list_models()),
            2
        )

    def test_gpt_configuration(self):
        model = self.manager.get_model("gpt_oss")

        self.assertEqual(
            model["model_id"],
            "openai/gpt-oss-20b"
        )

    def test_qwen_configuration(self):
        model = self.manager.get_model("qwen")

        self.assertEqual(
            model["model_id"],
            "qwen/qwen3.8-27b"
        )

    def test_invalid_model(self):
        with self.assertRaises(ValueError):
            self.manager.get_model("invalid")

    @patch("src.models.model_manager.LLMClient")
    def test_gpt_client(self, mock_client):
        client = self.manager.create_client("gpt_oss")

        self.assertEqual(
            client.model,
            "openai/gpt-oss-20b"
        )

    @patch("src.models.model_manager.LLMClient")
    def test_qwen_client(self, mock_client):
        client = self.manager.create_client("qwen")

        self.assertEqual(
            client.model,
            "qwen/qwen3.8-27b"
        )

    @patch("src.models.model_manager.LLMClient")
    def test_default_client(self, mock_client):
        client = self.manager.create_client()

        self.assertEqual(
            client.model,
            "openai/gpt-oss-20b"
        )

    @patch("src.models.model_manager.RAGPipeline")
    @patch("src.models.model_manager.LLMClient")
    def test_pipeline_injection(
        self,
        mock_client,
        mock_pipeline
    ):
        self.manager.create_pipeline("qwen")

        mock_pipeline.assert_called_once_with(
            llm_client=mock_client.return_value
        )

    @patch("src.models.model_manager.RAGPipeline")
    @patch("src.models.model_manager.LLMClient")
    def test_pipeline_factory(
        self,
        mock_client,
        mock_pipeline
    ):
        factory = self.manager.pipeline_factory("qwen")

        retriever = object()

        factory(retriever=retriever)

        mock_pipeline.assert_called_once_with(
            llm_client=mock_client.return_value,
            retriever=retriever
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
