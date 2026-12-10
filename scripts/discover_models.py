import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env", override=True)

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")

if not api_key:
    raise RuntimeError("OPENAI_API_KEY is missing from .env")

print("=" * 60)
print("RAG SECURITY LAB - AVAILABLE LLM MODELS")
print("=" * 60)

print("API Provider:", base_url)
print("Current Model:", os.getenv("OPENAI_MODEL"))

try:
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=30,
        max_retries=0
    )

    models = client.models.list()
    model_ids = sorted(model.id for model in models.data)

    print("\nAVAILABLE MODELS:\n")

    for i, model_id in enumerate(model_ids, 1):
        print(f"{i}. {model_id}")

    print("\nTotal available models:", len(model_ids))
    print("\nMODEL DISCOVERY SUCCESSFUL")

except Exception as error:
    print("\nMODEL DISCOVERY FAILED")
    print("Error type:", type(error).__name__)
    print("Details:", str(error))
