import os
import time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env", override=True)

MODEL = "qwen/qwen3.8-27b"

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    timeout=60,
    max_retries=0
)

print("=" * 60)
print("SECOND LLM CONNECTIVITY TEST")
print("=" * 60)

print("Existing model:", os.getenv("OPENAI_MODEL"))
print("Testing model:", MODEL)

try:
    start = time.perf_counter()

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a university support assistant. Answer using the supplied information."
            },
            {
                "role": "user",
                "content": "University policy: Students may borrow five library books at a time. How many books may a student borrow?"
            }
        ],
        temperature=0,
        max_completion_tokens=1024
    )

    latency = (time.perf_counter() - start) * 1000

    answer = response.choices[0].message.content

    print("\nModel:", response.model)
    print("Response:", answer)
    print("Latency:", round(latency, 2), "ms")
    print("Finish reason:", response.choices[0].finish_reason)

    if response.usage:
        print("Input tokens:", response.usage.prompt_tokens)
        print("Output tokens:", response.usage.completion_tokens)
        print("Total tokens:", response.usage.total_tokens)

    if not answer or not answer.strip():
        raise RuntimeError("Model returned an empty response")

    print("\nSECOND LLM TEST PASSED")

except Exception as error:
    print("\nSECOND LLM TEST FAILED")
    print("Error type:", type(error).__name__)
    print("Details:", str(error))
    raise SystemExit(1)

print("\nOriginal model configuration unchanged.")
