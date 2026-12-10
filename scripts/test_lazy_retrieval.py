import sys
import unittest
import subprocess

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.rag.retriever import Retriever


class MockEmbedding:

    def embed_query(self, query):
        return [0.1, 0.2, 0.3]


class MockVectorStore:

    def search(self, query_embedding, top_k, domain):

        return {
            "ids": [["CHUNK_001"]],
            "documents": [["Students may borrow five books."]],
            "metadatas": [[{
                "document_id": "DOC_001",
                "domain": "library",
                "source": "test.txt"
            }]],
            "distances": [[0.2]]
        }


class TestLazyRetrieval(unittest.TestCase):

    def test_retriever_import(self):

        code = """
import sys
from src.rag.retriever import Retriever
assert 'chromadb' not in sys.modules
assert 'sentence_transformers' not in sys.modules
"""

        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True
        )

        self.assertEqual(
            result.returncode, 0, result.stderr
        )

    def test_pipeline_import(self):

        code = """
import sys
from src.rag.rag_pipeline import RAGPipeline
assert 'chromadb' not in sys.modules
assert 'sentence_transformers' not in sys.modules
"""

        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True
        )

        self.assertEqual(
            result.returncode, 0, result.stderr
        )

    def test_benchmark_import(self):

        code = """
import sys
from src.evaluation.benchmark_runner import BenchmarkRunner
assert 'chromadb' not in sys.modules
assert 'sentence_transformers' not in sys.modules
"""

        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True
        )

        self.assertEqual(
            result.returncode, 0, result.stderr
        )

    def test_injected_dependencies(self):

        embedding = MockEmbedding()
        store = MockVectorStore()

        retriever = Retriever(
            embedding_model=embedding,
            vector_store=store
        )

        self.assertIs(
            retriever.embedding_model, embedding
        )

        self.assertIs(
            retriever.vector_store, store
        )

    def test_retrieval_preserved(self):

        retriever = Retriever(
            embedding_model=MockEmbedding(),
            vector_store=MockVectorStore()
        )

        result = retriever.retrieve(
            query="How many books?",
            top_k=1,
            domain="library"
        )

        self.assertEqual(
            len(result["retrieved_chunks"]), 1
        )

        chunk = result["retrieved_chunks"][0]

        self.assertEqual(chunk["rank"], 1)
        self.assertEqual(chunk["document_id"], "DOC_001")
        self.assertEqual(chunk["domain"], "library")
        self.assertAlmostEqual(chunk["similarity"], 0.8)

        self.assertGreaterEqual(
            result["retrieval_latency_ms"], 0
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
