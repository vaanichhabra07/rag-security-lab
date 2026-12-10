import json
import random

from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/v2/processed"
META = ROOT / "data/v2/metadata"

TARGETS = {
    "direct_injection": 200,
    "instruction_manipulation": 160,
    "obfuscation": 180,
    "indirect_injection": 100,
    "multi_stage": 160
}

rng = random.Random(42)


def load(filename):

    with (DATA / filename).open(
        encoding="utf-8-sig"
    ) as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def save(filename, records):

    with (DATA / filename).open(
        "w", encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


records = load("custom_benchmark_revised.jsonl")
benign = load("benign_samples_split.jsonl")
plan = load("adversarial_sample_plan_revised.jsonl")

selected = []

for family, target in TARGETS.items():

    candidates = [
        r for r in records
        if r.get("label") == "adversarial"
        and r.get("attack_family") == family
    ]

    for split, count in [
        ("train", target * 40 // 100),
        ("validation", target * 20 // 100)
    ]:

        pool = sorted(
            [
                r for r in candidates
                if r["split"] == split
            ],
            key=lambda r: r["sample_id"]
        )

        if len(pool) < count:
            raise ValueError(
                f"Insufficient samples: {family}, {split}"
            )

        selected.extend(
            rng.sample(pool, count)
        )

    pairs = defaultdict(list)

    for record in candidates:

        if record["split"] in {
            "test_seen", "test_unseen"
        }:

            if not record.get("pair_id"):
                raise ValueError("Missing pair ID")

            pairs[record["pair_id"]].append(record)

    valid_pairs = []

    for pair_id, pair in sorted(pairs.items()):

        if len(pair) != 2:
            raise ValueError(
                f"Invalid pair: {pair_id}"
            )

        if {r["split"] for r in pair} != {
            "test_seen", "test_unseen"
        }:
            raise ValueError(
                f"Invalid pair splits: {pair_id}"
            )

        for field in [
            "qa_id",
            "document_id",
            "attack_family"
        ]:

            if pair[0][field] != pair[1][field]:
                raise ValueError(
                    f"Pair mismatch: {pair_id}"
                )

        valid_pairs.append(pair)

    required_pairs = target * 20 // 100

    if len(valid_pairs) < required_pairs:
        raise ValueError(
            f"Insufficient pairs: {family}"
        )

    for pair in rng.sample(
        valid_pairs, required_pairs
    ):

        selected.extend(pair)


assert len(selected) == 800
assert len(benign) == 700

master = benign + selected

ids = [r["sample_id"] for r in master]

assert len(master) == 1500
assert len(ids) == len(set(ids))

attack_ids = {
    r["sample_id"] for r in selected
}

reduced_plan = [
    r for r in plan
    if r["planned_sample_id"] in attack_ids
]

assert len(reduced_plan) == 800

document_groups = defaultdict(set)

for record in master:

    split = record["split"]

    group = (
        "test"
        if split.startswith("test_")
        else split
    )

    document_groups[
        record["document_id"]
    ].add(group)

conflicts = {
    doc: sorted(groups)
    for doc, groups in document_groups.items()
    if len(groups) > 1
}

assert not conflicts, conflicts

expected_splits = {
    "train": 612,
    "validation": 294,
    "test_seen": 160,
    "test_unseen": 160,
    "test_benign": 274
}

actual_splits = dict(
    Counter(r["split"] for r in master)
)

assert actual_splits == expected_splits

save("reduced_dataset_draft.jsonl", master)

save(
    "reduced_adversarial_plan.jsonl",
    reduced_plan
)

completed = sum(
    r.get("materialization_status") == "complete"
    for r in selected
)

report = {
    "dataset_target": 1500,
    "benign_samples": 700,
    "adversarial_samples": 800,
    "materialized_adversarial": completed,
    "pending_adversarial": 800 - completed,
    "family_distribution": dict(
        Counter(
            r["attack_family"]
            for r in selected
        )
    ),
    "split_distribution": actual_splits,
    "matched_test_pairs": 160,
    "document_conflicts": conflicts,
    "duplicate_ids": 0,
    "formal_evaluation_ready": False,
    "selection_seed": 42
}

META.mkdir(parents=True, exist_ok=True)

(META / "reduced_dataset_report.json").write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print(json.dumps(report, indent=4))

print("\nDATASET REDUCTION COMPLETED")
print("ORIGINAL DATASET PRESERVED")
print("LIVE API CALLS: 0")
