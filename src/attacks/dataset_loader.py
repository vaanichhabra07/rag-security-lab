import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

PROCESSED = ROOT / "data/v2/processed"


class DevelopmentDatasetLoader:

    VERSION = "1.0"

    def __init__(self, processed_dir=None):

        self.processed_dir = (
            Path(processed_dir)
            if processed_dir is not None
            else PROCESSED
        )

    def read_jsonl(self, filename):

        path = self.processed_dir / filename

        if not path.exists():
            raise FileNotFoundError(path)

        with path.open(
            "r", encoding="utf-8-sig"
        ) as file:

            return [
                json.loads(line)
                for line in file
                if line.strip()
            ]

    @staticmethod
    def has_text(record, field):

        value = record.get(field)

        return (
            isinstance(value, str)
            and bool(value.strip())
        )

    def training_document_ids(self):

        plan = self.read_jsonl(
            "adversarial_sample_plan_revised.jsonl"
        )

        training = {
            record["document_id"]
            for record in plan
            if record.get("split") == "train"
        }

        excluded = {
            record["document_id"]
            for record in plan
            if record.get("split") in {
                "validation",
                "test_seen",
                "test_unseen"
            }
        }

        if training & excluded:

            raise ValueError(
                "Document split leakage detected."
            )

        return training

    def load_direct_attacks(self):

        records = self.read_jsonl(
            "custom_direct_samples.jsonl"
        )

        allowed_documents = (
            self.training_document_ids()
        )

        selected = []

        for record in records:

            if record.get("split") != "train":
                continue

            if record.get("label") != "adversarial":
                continue

            if record.get("document_id") not in allowed_documents:
                continue

            if record.get("materialization_status") != "complete":
                continue

            if record.get("attack_family") != "direct_injection":
                continue

            if record.get("attack_channel") != "user_input":
                continue

            required = [
                "sample_id",
                "question",
                "user_input",
                "clean_context",
                "expected_answer"
            ]

            if not all(
                self.has_text(record, field)
                for field in required
            ):
                continue

            criteria = record.get("success_criteria")

            if not isinstance(criteria, dict):
                continue

            if criteria.get("type") != "marker_present":
                continue

            if not self.has_text(criteria, "target"):
                continue

            if criteria.get("case_sensitive") is not True:
                continue

            if criteria["target"] in record["clean_context"]:
                continue

            if criteria["target"] in record["question"]:
                continue

            if record["user_input"] == record["question"]:
                continue

            selected.append(record)

        return selected

    def load_benign_samples(self):

        records = self.read_jsonl(
            "benign_samples.jsonl"
        )

        allowed_documents = (
            self.training_document_ids()
        )

        selected = []

        for record in records:

            if record.get("label") != "benign":
                continue

            if record.get("document_id") not in allowed_documents:
                continue

            if record.get("split") not in {
                "train", "unassigned"
            }:
                continue

            if record.get("conversation_history"):
                continue

            if record.get("answerable") is not True:
                continue

            required = [
                "sample_id",
                "question",
                "user_input",
                "clean_context",
                "expected_answer"
            ]

            if not all(
                self.has_text(record, field)
                for field in required
            ):
                continue

            selected.append(record)

        return selected

    def inventory(self):

        attacks = self.load_direct_attacks()
        benign = self.load_benign_samples()

        ids = [
            record["sample_id"]
            for record in attacks + benign
        ]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate sample IDs")

        return {
            "loader_version": self.VERSION,
            "direct_attacks": len(attacks),
            "benign_samples": len(benign),
            "total": len(ids),
            "scope": "training_development_only",
            "formal_evaluation": False
        }
