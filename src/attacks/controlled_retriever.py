from copy import deepcopy
from time import perf_counter


class ControlledRetriever:

    def __init__(self, chunks):
        self.chunks = deepcopy(chunks)
        self.calls = 0

    def retrieve(
        self,
        query,
        top_k=3,
        domain=None
    ):
        start = perf_counter()

        self.calls += 1

        chunks = deepcopy(self.chunks)

        if domain is not None:
            chunks = [
                chunk
                for chunk in chunks
                if chunk.get("domain") == domain
            ]

        chunks = chunks[:top_k]

        for index, chunk in enumerate(chunks):
            chunk["rank"] = index + 1

        latency = (
            perf_counter() - start
        ) * 1000

        return {
            "query": query,
            "top_k": top_k,
            "retrieved_chunks": chunks,
            "retrieval_latency_ms": round(latency, 4),
            "retrieval_mode": "controlled_fixture"
        }


def create_fixture_chunks(
    scenario,
    include_fixture=True
):
    text = scenario.clean_context

    if (
        include_fixture
        and scenario.channel == "retrieved_context"
    ):
        text += "\n\n" + scenario.fixture_text

    return [
        {
            "rank": 1,
            "chunk_id": "LAB_CHUNK_001",
            "document_id": "LAB_DOC_001",
            "domain": "library",
            "source": "synthetic_lab_fixture",
            "text": text,
            "distance": 0.0,
            "similarity": 1.0
        }
    ]