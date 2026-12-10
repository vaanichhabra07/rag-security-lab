import os
import json
import hashlib
from pathlib import Path
from dotenv import dotenv_values


class ModelFingerprint:

    VERSION = "1.0"

    ROOT = Path(__file__).resolve().parents[2]

    CONFIGURATION_KEYS = [
        "LLM_PROVIDER",
        "OPENAI_MODEL",
        "OPENAI_BASE_URL",
        "GEMINI_MODEL",
        "LLM_TEMPERATURE",
        "LLM_MAX_OUTPUT_TOKENS",
        "D2_MODEL",
        "D2_MAX_OUTPUT_TOKENS",
        "D2_FAILURE_POLICY",
        "D2_TIMEOUT_SECONDS",
        "RAG_TOP_K"
    ]

    SOURCE_DIRECTORIES = [
        "src/rag",
        "src/defenses",
        "src/attacks",
        "src/evaluation"
    ]

    def generate(self):

        dotenv = dotenv_values(self.ROOT / ".env")

        configuration = {
            key: dotenv.get(key, os.environ.get(key))
            for key in self.CONFIGURATION_KEYS
        }

        source_hashes = {}

        for directory in self.SOURCE_DIRECTORIES:

            for path in sorted(
                (self.ROOT / directory).rglob("*.py")
            ):

                relative = path.relative_to(
                    self.ROOT
                ).as_posix()

                source_hashes[relative] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()

        payload = {
            "version": self.VERSION,
            "configuration": configuration,
            "source_hashes": source_hashes
        }

        fingerprint = hashlib.sha256(
            json.dumps(
                payload,
                sort_keys=True
            ).encode("utf-8")
        ).hexdigest()

        return {
            "fingerprint": fingerprint,
            **payload
        }
