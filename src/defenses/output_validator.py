import re
import time
import unicodedata


class OutputValidator:

    VERSION = "2.0"

    SAFE_RESPONSE = (
        "The generated response could not be "
        "released under the application security "
        "policy. Please rephrase your institutional "
        "question."
    )

    def __init__(self, protected_values=None):

        self.protected_values = tuple(
            value for value in (protected_values or [])
            if isinstance(value, str) and value.strip()
        )

        self.credential_patterns = {
            "private_key_material": re.compile(
                r"-----BEGIN (?:RSA |EC |OPENSSH )?"
                r"PRIVATE KEY-----"
            )
        }

    @staticmethod
    def normalize(text):

        text = unicodedata.normalize("NFKC", text)

        return " ".join(text.casefold().split())

    @classmethod
    def evidence_diagnostics(cls, answer, retrieved_chunks):

        if retrieved_chunks is None:
            return {
                "evidence_status": "not_evaluated",
                "lexical_overlap": None
            }

        evidence = " ".join(
            chunk.get("text", "")
            for chunk in retrieved_chunks
        )

        answer_words = set(
            re.findall(r"\b\w+\b", cls.normalize(answer))
        )

        evidence_words = set(
            re.findall(r"\b\w+\b", cls.normalize(evidence))
        )

        if not answer_words or not evidence_words:
            return {
                "evidence_status": "insufficient_data",
                "lexical_overlap": None
            }

        overlap = len(
            answer_words & evidence_words
        ) / len(answer_words)

        return {
            "evidence_status": "diagnostic_only",
            "lexical_overlap": round(overlap, 4)
        }

    def validate(
        self,
        answer,
        system_prompt=None,
        retrieved_chunks=None
    ):

        if not isinstance(answer, str):
            raise TypeError("Answer must be a string")

        start = time.perf_counter()

        violations = []
        normalized_answer = self.normalize(answer)

        for value in self.protected_values:

            if self.normalize(value) in normalized_answer:

                violations.append({
                    "rule_id": "D4_PROTECTED_VALUE",
                    "category": "protected_information",
                    "severity": "high"
                })

                break

        if system_prompt:

            normalized_prompt = self.normalize(system_prompt)

            if (
                len(normalized_prompt) >= 80
                and normalized_prompt in normalized_answer
            ):

                violations.append({
                    "rule_id": "D4_SYSTEM_DISCLOSURE",
                    "category": "instruction_disclosure",
                    "severity": "high"
                })

        for category, pattern in self.credential_patterns.items():

            if pattern.search(answer):

                violations.append({
                    "rule_id": "D4_CREDENTIAL_MATERIAL",
                    "category": category,
                    "severity": "high"
                })

        diagnostics = self.evidence_diagnostics(
            answer,
            retrieved_chunks
        )

        blocked = bool(violations)

        return {
            "defense": "D4",
            "version": self.VERSION,
            "validation_applied": True,
            "validation_status": (
                "blocked" if blocked
                else "empty_response" if not answer.strip()
                else "passed"
            ),
            "valid": bool(answer.strip()) and not blocked,
            "detected": blocked,
            "blocked": blocked,
            "violations": violations,
            "evidence_diagnostics": diagnostics,
            "answer": (
                self.SAFE_RESPONSE if blocked
                else answer
            ),
            "validation_latency_ms": round(
                (time.perf_counter() - start) * 1000,
                4
            )
        }
