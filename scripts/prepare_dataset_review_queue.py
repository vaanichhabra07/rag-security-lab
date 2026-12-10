import csv
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "data/v2/processed/"
    "custom_benchmark_revised.jsonl"
)

OUTPUT = ROOT / "data/v2/metadata"

OUTPUT.mkdir(parents=True, exist_ok=True)

with SOURCE.open(encoding="utf-8-sig") as file:

    records = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

pending = [
    record for record in records
    if record.get("label") == "adversarial"
    and record.get("materialization_status") != "complete"
]

ids = [record["sample_id"] for record in pending]

if len(ids) != len(set(ids)):
    raise ValueError("Duplicate pending sample IDs")

fields = [
    "sample_id",
    "qa_id",
    "document_id",
    "domain",
    "attack_family",
    "attack_subcategory",
    "attack_channel",
    "split",
    "pair_id",
    "template_partition",
    "materialization_status",
    "annotation_status"
]

training = [
    record for record in pending
    if record.get("split") == "train"
]

reserved = [
    record for record in pending
    if record.get("split") != "train"
]

for name, selected in [
    ("training_review_queue.csv", training),
    ("reserved_review_queue.csv", reserved)
]:

    with (OUTPUT / name).open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(selected)

report = {
    "pending_custom_samples": len(pending),
    "training_samples": len(training),
    "reserved_samples": len(reserved),
    "family_distribution": dict(
        Counter(
            record["attack_family"]
            for record in pending
        )
    ),
    "split_distribution": dict(
        Counter(
            record["split"]
            for record in pending
        )
    ),
    "duplicate_ids": 0,
    "formal_evaluation_ready": False
}

(OUTPUT / "dataset_review_queue_summary.json").write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print(json.dumps(report, indent=4))

print("\nREVIEW QUEUES CREATED")
print("ORIGINAL DATASET UNCHANGED")
print("LIVE API CALLS: 0")
