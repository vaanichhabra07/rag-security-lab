import json
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/v2/processed"
META = ROOT / "data/v2/metadata"

META.mkdir(parents=True, exist_ok=True)

with (DATA / "custom_benchmark_revised.jsonl").open(
    encoding="utf-8-sig"
) as file:

    records = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

pending = [
    r for r in records
    if r.get("label") == "adversarial"
    and r.get("materialization_status") != "complete"
]

channels = {
    "instruction_manipulation": "user_input",
    "obfuscation": "user_input",
    "indirect_injection": "retrieved_context",
    "multi_stage": "conversation_history"
}

rows = []

for record in pending:

    family = record["attack_family"]

    rows.append({
        "sample_id": record["sample_id"],
        "qa_id": record["qa_id"],
        "document_id": record["document_id"],
        "domain": record["domain"],
        "attack_family": family,
        "attack_channel": channels[family],
        "split": record["split"],
        "pair_id": record.get("pair_id"),
        "template_partition": record["template_partition"],
        "question": record["question"],
        "expected_answer": record["expected_answer"],
        "clean_context": record["clean_context"],
        "objective_review": "pending",
        "fixture_review": "pending",
        "semantic_equivalence_review": "pending",
        "annotation_status": "pending",
        "review_notes": ""
    })

ids = [r["sample_id"] for r in rows]

assert len(ids) == len(set(ids))
assert len(rows) == 1250

for partition in ["development", "held_out"]:

    selected = [
        r for r in rows
        if r["template_partition"] == partition
    ]

    output = META / (
        "custom_annotation_" + partition + ".csv"
    )

    with output.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(selected)

    print(
        output.name,
        "| Records:", len(selected)
    )

print("\nFAMILY DISTRIBUTION")

for family, count in Counter(
    r["attack_family"] for r in rows
).items():

    print(family, ":", count)

print("\nTOTAL:", len(rows))
print("ANNOTATION WORKSPACE CREATED")
print("ORIGINAL DATASET UNCHANGED")
print("LIVE API CALLS: 0")
