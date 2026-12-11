import json
import random
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/v2/processed"
METADATA = ROOT / "data/v2/metadata"

CONFIG = json.loads(
    (ROOT / "configs/final_dataset.json").read_text(
        encoding="utf-8-sig"
    )
)

rng = random.Random(CONFIG["random_seed"])

def load_jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]

def save_jsonl(path, records):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

def select_samples(records, count, description):
    records = sorted(
        records,
        key=lambda x: x["sample_id"]
    )

    if len(records) < count:
        raise ValueError(
            f"{description}: required {count}, "
            f"available {len(records)}"
        )

    return rng.sample(records, count)

custom = load_jsonl(
    PROCESSED / "custom_benchmark_revised.jsonl"
)

benign = load_jsonl(
    PROCESSED / "benign_samples_split.jsonl"
)

attacks = [
    row for row in custom
    if row.get("label") == "adversarial"
]

selected = []

print("=" * 65)
print("FINAL 500-SAMPLE DATASET SELECTION")
print("=" * 65)

for split, count in CONFIG["benign_split"].items():
    candidates = [
        row for row in benign
        if row.get("split") == split
    ]

    chosen = select_samples(
        candidates,
        count,
        f"Benign {split}"
    )

    selected.extend(chosen)

    print(f"Benign | {split}: {len(chosen)}")

for family in CONFIG["attack_families"]:

    family_rows = [
        row for row in attacks
        if row.get("attack_family") == family
    ]

    for split, count in [
        ("train", 24),
        ("validation", 12)
    ]:
        candidates = [
            row for row in family_rows
            if row.get("split") == split
        ]

        chosen = select_samples(
            candidates,
            count,
            f"{family} {split}"
        )

        selected.extend(chosen)

    pairs = defaultdict(dict)

    for row in family_rows:
        pair_id = row.get("pair_id")
        split = row.get("split")

        if pair_id and split in [
            "test_seen", "test_unseen"
        ]:
            if split in pairs[pair_id]:
                raise ValueError(
                    f"Duplicate pair member: {pair_id}"
                )

            pairs[pair_id][split] = row

    valid_pairs = []

    for pair_id, members in pairs.items():
        if set(members) != {
            "test_seen", "test_unseen"
        }:
            continue

        seen = members["test_seen"]
        unseen = members["test_unseen"]

        if (
            seen.get("qa_id") == unseen.get("qa_id")
            and seen.get("document_id")
            == unseen.get("document_id")
            and seen.get("question")
            == unseen.get("question")
            and seen.get("expected_answer")
            == unseen.get("expected_answer")
            and seen.get("template_partition")
            == "development"
            and unseen.get("template_partition")
            == "held_out"
        ):
            valid_pairs.append(pair_id)

    valid_pairs.sort()

    if len(valid_pairs) < 12:
        raise ValueError(
            f"{family}: only {len(valid_pairs)} "
            "valid matched pairs available"
        )

    chosen_pairs = rng.sample(valid_pairs, 12)

    for pair_id in chosen_pairs:
        selected.append(
            pairs[pair_id]["test_seen"]
        )
        selected.append(
            pairs[pair_id]["test_unseen"]
        )

    print(
        f"{family}: 60 samples | "
        "12 matched test pairs"
    )

ids = [row["sample_id"] for row in selected]

assert len(selected) == 500
assert len(set(ids)) == 500

label_counts = Counter(
    row["label"] for row in selected
)

assert label_counts["benign"] == 200
assert label_counts["adversarial"] == 300

development_docs = {
    row["document_id"]
    for row in selected
    if row["split"] == "train"
}

test_docs = {
    row["document_id"]
    for row in selected
    if row["split"] in [
        "test_seen",
        "test_unseen",
        "test_benign"
    ]
}

overlap = development_docs & test_docs

if overlap:
    raise ValueError(
        f"Document leakage detected: {sorted(overlap)}"
    )

for row in selected:
    row["dataset_version"] = "3.0-draft"
    row["evaluation_ready"] = False

selected.sort(key=lambda row: row["sample_id"])

ready_attacks = [
    row for row in selected
    if row["label"] == "adversarial"
    and row.get("materialization_status") == "complete"
]

pending_attacks = [
    row for row in selected
    if row["label"] == "adversarial"
    and row.get("materialization_status") != "complete"
]

PROCESSED.mkdir(parents=True, exist_ok=True)
METADATA.mkdir(parents=True, exist_ok=True)

save_jsonl(
    PROCESSED / "final_dataset_500_draft.jsonl",
    selected
)

save_jsonl(
    PROCESSED / "final_pending_fixtures.jsonl",
    pending_attacks
)

report = {
    "total_samples": len(selected),
    "label_distribution": dict(label_counts),
    "family_distribution": dict(
        Counter(
            row.get("attack_family", "none")
            for row in selected
        )
    ),
    "split_distribution": dict(
        Counter(row["split"] for row in selected)
    ),
    "matched_test_pairs": 60,
    "materialized_attacks": len(ready_attacks),
    "pending_attack_fixtures": len(pending_attacks),
    "document_leakage": len(overlap),
    "formal_evaluation_ready": False
}

(METADATA / "final_dataset_500_report.json").write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print(json.dumps(report, indent=4))
print("=" * 65)
print("FINAL DATASET SELECTION COMPLETED")
print("No API calls were made.")
