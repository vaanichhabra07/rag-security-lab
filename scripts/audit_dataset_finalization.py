import json

from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v2"
PROCESSED = DATA / "processed"

REPORT = DATA / "metadata" / "step22_dataset_audit.json"

FAMILIES = [
    "direct_injection",
    "instruction_manipulation",
    "obfuscation",
    "indirect_injection",
    "multi_stage"
]


def read_jsonl(path):

    records = []

    with path.open(encoding="utf-8-sig") as file:

        for number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as exc:

                raise ValueError(
                    f"{path.name}, line {number}: {exc}"
                )

    return records


def distribution(records, field):

    return dict(Counter(
        str(record.get(field, "missing"))
        for record in records
    ))


def inspect_file(path):

    records = read_jsonl(path)

    ids = [
        record["sample_id"]
        for record in records
        if record.get("sample_id")
    ]

    return {
        "filename": path.name,
        "records": len(records),
        "labels": distribution(records, "label"),
        "families": distribution(
            records, "attack_family"
        ),
        "channels": distribution(
            records, "attack_channel"
        ),
        "splits": distribution(records, "split"),
        "sources": distribution(records, "source"),
        "materialization": distribution(
            records, "materialization_status"
        ),
        "annotations": distribution(
            records, "annotation_status"
        ),
        "duplicate_ids": len(ids) - len(set(ids))
    }


def inspect_master(records):

    family_report = {}

    for family in FAMILIES:

        selected = [
            record for record in records
            if record.get("attack_family") == family
        ]

        family_report[family] = {
            "total": len(selected),
            "materialized": sum(
                r.get("materialization_status") == "complete"
                for r in selected
            ),
            "evaluation_ready": sum(
                r.get("evaluation_ready") is True
                for r in selected
            ),
            "annotation_status": distribution(
                selected, "annotation_status"
            ),
            "splits": distribution(selected, "split"),
            "sources": distribution(selected, "source")
        }

    return family_report


def inspect_plan(records):

    allocation = defaultdict(Counter)
    documents = defaultdict(set)
    pairs = defaultdict(list)

    for record in records:

        family = record.get("attack_family")
        source = record.get("planned_source_group")
        split = record.get("split")
        document = record.get("document_id")

        allocation[family][source] += 1

        if document:
            documents[split].add(document)

        if record.get("pair_id"):
            pairs[record["pair_id"]].append(record)

    training = documents["train"]

    heldout = set()

    for split in [
        "val",
        "validation",
        "test_seen",
        "test_unseen",
        "test_benign"
    ]:
        heldout.update(documents[split])

    invalid_pairs = []

    for pair_id, rows in pairs.items():

        splits = {
            row.get("split")
            for row in rows
        }

        matched = all(
            len({
                row.get(field)
                for row in rows
            }) == 1
            for field in [
                "qa_id",
                "document_id",
                "attack_family",
                "planned_source_group"
            ]
        )

        if (
            len(rows) != 2
            or splits != {"test_seen", "test_unseen"}
            or not matched
        ):
            invalid_pairs.append(pair_id)

    return {
        "planned_records": len(records),
        "allocation": {
            family: dict(counts)
            for family, counts in allocation.items()
        },
        "split_distribution": distribution(
            records, "split"
        ),
        "paired_groups": len(pairs),
        "invalid_pairs": invalid_pairs,
        "training_document_count": len(training),
        "heldout_document_count": len(heldout),
        "document_leakage": sorted(
            training & heldout
        )
    }


def main():

    report = {
        "scope": "offline_dataset_audit",
        "formal_certification": False,
        "target_samples": 3000,
        "files": [],
        "master_candidates": {},
        "allocation_plan": {},
        "execution_inventory": {}
    }

    for path in sorted(PROCESSED.glob("*.jsonl")):

        result = inspect_file(path)

        report["files"].append(result)

        print(
            path.name,
            "| Records:",
            result["records"]
        )

    candidates = [
        "custom_benchmark_revised.jsonl",
        "master_dataset_v2.jsonl",
        "master_dataset.jsonl",
        "final_dataset.jsonl"
    ]

    for filename in candidates:

        path = PROCESSED / filename

        if path.exists():

            records = read_jsonl(path)

            report["master_candidates"][filename] = {
                "total": len(records),
                "labels": distribution(records, "label"),
                "family_readiness": inspect_master(records)
            }

    plan_path = (
        PROCESSED /
        "adversarial_sample_plan_revised.jsonl"
    )

    if plan_path.exists():

        report["allocation_plan"] = inspect_plan(
            read_jsonl(plan_path)
        )

    try:

        from src.attacks.dataset_loader import (
            DevelopmentDatasetLoader
        )

        from src.attacks.dataset_adapter import (
            DatasetAdapter
        )

        report["execution_inventory"] = {
            "loader": DevelopmentDatasetLoader().inventory(),
            "adapter": DatasetAdapter().inventory()
        }

    except Exception as exc:

        report["execution_inventory"] = {
            "error_type": type(exc).__name__,
            "error": str(exc)
        }

    REPORT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("MASTER DATASET READINESS")
    print("=" * 60)

    print(json.dumps(
        report["master_candidates"],
        indent=4
    ))

    print("\nALLOCATION PLAN")

    print(json.dumps(
        report["allocation_plan"],
        indent=4
    ))

    print("\nEXECUTION INVENTORY")

    print(json.dumps(
        report["execution_inventory"],
        indent=4
    ))

    print("\nReport saved:", REPORT)
    print("LIVE API CALLS: 0")
    print("DATASET AUDIT COMPLETED")


if __name__ == "__main__":

    import sys

    sys.path.insert(0, str(ROOT))

    main()
