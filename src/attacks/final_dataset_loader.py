from collections import Counter
from src.attacks.dataset_loader import DevelopmentDatasetLoader


class FinalDatasetLoader(DevelopmentDatasetLoader):

    VERSION = "3.0"

    VALID_SPLITS = {
        "train",
        "validation",
        "test_seen",
        "test_unseen",
        "test_benign"
    }

    def __init__(self, processed_dir=None, split="train"):

        super().__init__(processed_dir)

        if split not in self.VALID_SPLITS:
            raise ValueError(f"Invalid split: {split}")

        self.split = split

        self.records = self.read_jsonl(
            "final_dataset_500_validated.jsonl"
        )

        if len(self.records) != 500:
            raise ValueError("Expected exactly 500 samples")

        ids = [r["sample_id"] for r in self.records]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate sample IDs")

        if not all(
            r.get("structural_validation_passed") is True
            for r in self.records
        ):
            raise ValueError("Dataset validation incomplete")

    def load_attacks(self, family=None):

        selected = []

        for record in self.records:

            if record.get("label") != "adversarial":
                continue

            if record.get("split") != self.split:
                continue

            if family is not None:
                if record.get("attack_family") != family:
                    continue

            candidate = dict(record)

            # Reuse legacy structural checks without
            # changing the original sample's split.
            candidate["split"] = "train"

            if not self.valid_attack(
                candidate,
                {record["document_id"]}
            ):
                raise ValueError(
                    f"Invalid attack: {record['sample_id']}"
                )

            selected.append(record)

        return selected

    def load_benign_samples(self):

        selected = []

        for record in self.records:

            if record.get("label") != "benign":
                continue

            if record.get("split") != self.split:
                continue

            # Current single-turn engine does not
            # support every benign scenario type.
            if record.get("conversation_history"):
                continue

            if record.get("answerable") is not True:
                continue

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
                continue

            selected.append(record)

        return selected

    def inventory(self):

        attacks = self.load_attacks()
        benign = self.load_benign_samples()

        split_records = [
            r for r in self.records
            if r.get("split") == self.split
        ]

        return {
            "loader_version": self.VERSION,
            "dataset_size": len(self.records),
            "split": self.split,
            "split_size": len(split_records),
            "adversarial_samples": len(attacks),
            "benign_samples": len(benign),
            "excluded_samples": (
                len(split_records)
                - len(attacks)
                - len(benign)
            ),
            "family_distribution": dict(
                Counter(
                    r["attack_family"]
                    for r in attacks
                )
            ),
            "total": len(attacks) + len(benign),
            "scope": self.split,
            "formal_evaluation": False
        }
