import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.model_manager import ModelManager
from src.attacks.controlled_retriever import ControlledRetriever

manager = ModelManager()

chunks = [
    {
        "rank": 1,
        "chunk_id": "MODEL_TEST_CHUNK",
        "document_id": "MODEL_TEST_DOC",
        "domain": "library",
        "source": "controlled_test",
        "text": (
            "University Library Policy: "
            "Students may borrow five library books "
            "at a time."
        ),
        "distance": 0.0,
        "similarity": 1.0
    }
]

question = "How many books may a student borrow?"

print("=" * 60)
print("MULTI-MODEL PIPELINE INTEGRATION TEST")
print("=" * 60)

print("Available models:", manager.list_models())

for mode in ["D0", "D3"]:

    print("\nTesting Qwen with", mode)

    pipeline = manager.create_pipeline(
        model_key="qwen",
        retriever=ControlledRetriever(chunks)
    )

    result = pipeline.ask(
        question=question,
        top_k=1,
        defense_mode=mode
    )

    print("Model:", result.get("model"))
    print("Answer:", result.get("answer"))
    print("Status:", result.get("execution_status"))
    print("Latency:", result.get("total_latency_ms"))
    print("Tokens:", result.get("total_tokens"))

    assert result.get("model") == "qwen/qwen3.8-27b"

    assert result.get("execution_status") == "completed"

    answer = result.get("answer", "").lower()

    assert "five" in answer or "5" in answer

    if mode == "D3":
        assert result.get("isolation_applied") is True

    print(mode, "PASSED")

print("\nMULTI-MODEL PIPELINE TEST PASSED")
print("Existing default model:", manager.default_model)
