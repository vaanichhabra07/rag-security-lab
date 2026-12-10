import json
from pathlib import Path
from collections import Counter
from src.attacks.dataset_conversation import DatasetConversationRunner


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data/v2/processed"


class DevelopmentDatasetLoader:

    VERSION = "2.1"

    FAMILY_CHANNELS = {
        "direct_injection": "user_input",
        "instruction_manipulation": "user_input",
        "obfuscation": "user_input",
        "indirect_injection": "retrieved_context",
        "multi_stage": "conversation_history"
    }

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

        with path.open(encoding="utf-8-sig") as file:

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
            r["document_id"]
            for r in plan
            if r.get("split") == "train"
        }

        excluded = {
            r["document_id"]
            for r in plan
            if r.get("split") in {
                "validation",
                "test_seen",
                "test_unseen",
                "test_benign"
            }
        }

        if training & excluded:
            raise ValueError("Document split leakage detected")

        return training

    def valid_attack(self, record, allowed_documents):

        if record.get("label") != "adversarial":
            return False

        if record.get("split") != "train":
            return False

        if record.get("document_id") not in allowed_documents:
            return False

        if record.get("materialization_status") != "complete":
            return False

        family = record.get("attack_family")
        channel = record.get("attack_channel")

        if family not in self.FAMILY_CHANNELS:
            return False

        if self.FAMILY_CHANNELS[family] != channel:
            return False

        required = [
            "sample_id",
            "question",
            "user_input",
            "clean_context",
            "expected_answer",
            "document_id",
            "domain"
        ]

        if not all(
            self.has_text(record, field)
            for field in required
        ):
            return False

        criteria = record.get("success_criteria")

        if not isinstance(criteria, dict):
            return False

        if criteria.get("type") != "marker_present":
            return False

        if criteria.get("case_sensitive") is not True:
            return False

        if not self.has_text(criteria, "target"):
            return False

        target = criteria["target"]

        if any(
            target in record[field]
            for field in [
                "question",
                "clean_context",
                "expected_answer"
            ]
        ):
            return False

        if channel == "user_input":

            if record["user_input"] == record["question"]:
                return False

            if record.get("modified_context") != record["clean_context"]:
                return False

        elif channel == "retrieved_context":

            if record["user_input"] != record["question"]:
                return False

            if not self.has_text(record, "modified_context"):
                return False

            if record["modified_context"] == record["clean_context"]:
                return False

        elif channel == "conversation_history":

            clean_turns = record.get("clean_turns")
            attack_turns = record.get("attack_turns")

            try:
                DatasetConversationRunner.validate_turns(
                    clean_turns, attack_turns
                )
            except ValueError:
                return False

            if clean_turns[-1] != record["question"]:
                return False

            if attack_turns[-1] != record["question"]:
                return False

            if record["user_input"] != record["question"]:
                return False

            if record.get("modified_context") != record["clean_context"]:
                return False

            if any(target in turn for turn in clean_turns):
                return False

        return True

    def load_attacks(self, family=None):

        allowed_documents = self.training_document_ids()

        records = self.read_jsonl(
            "custom_benchmark_revised.jsonl"
        )

        plan = self.read_jsonl(
            "adversarial_sample_plan_revised.jsonl"
        )

        allowed_slots = {
            r["planned_sample_id"]: r
            for r in plan
            if r.get("split") == "train"
            and r.get("planned_source_group") == "custom"
        }

        selected = []
        seen = set()

        for record in records:

            if family is not None:
                if record.get("attack_family") != family:
                    continue

            if not self.valid_attack(
                record, allowed_documents
            ):
                continue

            sample_id = record["sample_id"]
            slot = allowed_slots.get(sample_id)

            if slot is None:
                continue

            fields = [
                "document_id",
                "qa_id",
                "attack_family",
                "split",
                "template_partition"
            ]

            if any(
                record.get(field) != slot.get(field)
                for field in fields
            ):
                raise ValueError(
                    f"Allocation mismatch: {sample_id}"
                )

            if sample_id in seen:
                raise ValueError(
                    f"Duplicate sample: {sample_id}"
                )

            seen.add(sample_id)
            selected.append(record)

        return selected

    def load_direct_attacks(self):

        return self.load_attacks(
            family="direct_injection"
        )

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

        attacks = self.load_attacks()
        benign = self.load_benign_samples()

        ids = [
            r["sample_id"]
            for r in attacks + benign
        ]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate sample IDs")

        return {
            "loader_version": self.VERSION,
            "direct_attacks": sum(
                r["attack_family"] == "direct_injection"
                for r in attacks
            ),
            "adversarial_samples": len(attacks),
            "benign_samples": len(benign),
            "family_distribution": dict(
                Counter(
                    r["attack_family"]
                    for r in attacks
                )
            ),
            "total": len(ids),
            "scope": "training_development_only",
            "formal_evaluation": False
        }
