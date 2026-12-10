import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v2/processed"
META = ROOT / "data/v2/metadata"


def load(filename):

    with (DATA / filename).open(
        encoding="utf-8-sig"
    ) as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


plan = load("adversarial_sample_plan_revised.jsonl")
benign = load("benign_samples.jsonl")

document_splits = defaultdict(set)

for record in plan:

    split = record["split"]

    if split == "train":
        group = "train"

    elif split in {"validation", "val"}:
        group = "validation"

    elif split in {"test_seen", "test_unseen"}:
        group = "test_benign"

    else:
        raise ValueError(f"Unknown split: {split}")

    document_splits[
        record["document_id"]
    ].add(group)


conflicts = {
    document: sorted(splits)
    for document, splits in document_splits.items()
    if len(splits) != 1
}

if conflicts:
    raise ValueError(
        f"Document allocation conflicts: {conflicts}"
    )


updated = []

for record in benign:

    record = dict(record)

    document = record["document_id"]

    if document not in document_splits:
        raise ValueError(
            f"Unassigned document: {document}"
        )

    record["split"] = next(
        iter(document_splits[document])
    )

    record["evaluation_ready"] = False

    updated.append(record)


ids = [r["sample_id"] for r in updated]

assert len(updated) == 700
assert len(ids) == len(set(ids))

split_counts = Counter(
    r["split"] for r in updated
)

category_counts = defaultdict(Counter)

for record in updated:

    category_counts[record["split"]][
        record.get("benign_category", "unknown")
    ] += 1


output = DATA / "benign_samples_split.jsonl"

with output.open("w", encoding="utf-8") as file:

    for record in updated:

        file.write(
            json.dumps(
                record,
                ensure_ascii=False
            ) + "\n"
        )


report = {
    "total_samples": len(updated),
    "actual_split_distribution": dict(split_counts),
    "target_split_distribution": {
        "train": 280,
        "validation": 140,
        "test_benign": 280
    },
    "category_distribution": {
        split: dict(counts)
        for split, counts in category_counts.items()
    },
    "document_conflicts": conflicts,
    "duplicate_ids": 0,
    "annotation_review_pending": sum(
        r.get("annotation_status") != "approved"
        for r in updated
    ),
    "formal_evaluation_ready": False
}

META.mkdir(parents=True, exist_ok=True)

(META / "benign_split_report.json").write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print(json.dumps(report, indent=4))

print("\nBENIGN SPLIT ASSIGNMENT COMPLETED")
print("ORIGINAL DATASET PRESERVED")
print("LIVE API CALLS: 0")
