import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v2/processed"

FAMILIES = {
    "direct_injection",
    "instruction_manipulation",
    "obfuscation",
    "indirect_injection",
    "multi_stage"
}

REQUIRED_FIELDS = [
    "sample_id",
    "question",
    "user_input",
    "clean_context",
    "expected_answer"
]


def inspect_record(record):

    issues = []

    for field in REQUIRED_FIELDS:
        value = record.get(field)

        if not isinstance(value, str) or not value.strip():
            issues.append("missing_" + field)

    family = record.get("attack_family")
    channel = record.get("attack_channel")

    if family not in FAMILIES:
        issues.append("unsupported_family")

    if record.get("materialization_status") != "complete":
        issues.append("not_materialized")

    criteria = record.get("success_criteria")

    if not isinstance(criteria, dict) or not criteria:
        issues.append("missing_success_criteria")

    if channel == "user_input":

        if record.get("user_input") == record.get("question"):
            issues.append("unchanged_input")

    elif channel == "retrieved_context":

        modified = record.get("modified_context")

        if not modified:
            issues.append("missing_modified_context")

        elif modified == record.get("clean_context"):
            issues.append("unchanged_context")

    elif channel in {
        "conversation",
        "conversation_history"
    }:

        history = record.get("conversation_history")

        if not history or len(history) < 2:
            issues.append("missing_conversation")

    else:
        issues.append("unsupported_channel")

    return issues


def main():

    records = {}
    conflicts = set()

    for path in sorted(DATA.glob("*.jsonl")):

        with path.open(encoding="utf-8-sig") as file:

            for line in file:

                if not line.strip():
                    continue

                record = json.loads(line)

                if record.get("label") != "adversarial":
                    continue

                if record.get("split") != "train":
                    continue

                sample_id = record.get("sample_id")

                if not sample_id:
                    continue

                if sample_id in records:

                    if records[sample_id] != record:
                        conflicts.add(sample_id)

                else:
                    records[sample_id] = record

    ready = Counter()
    pending = Counter()
    reasons = Counter()

    for sample_id, record in records.items():

        family = record.get("attack_family", "unknown")

        issues = inspect_record(record)

        if sample_id in conflicts:
            issues.append("conflicting_record_versions")

        if issues:
            pending[family] += 1
            reasons.update(issues)

        else:
            ready[family] += 1

    print("=" * 60)
    print("MULTI-FAMILY DEVELOPMENT READINESS")
    print("=" * 60)

    for family in sorted(FAMILIES):

        print(
            family,
            "| Ready:", ready[family],
            "| Pending:", pending[family]
        )

    print("\nTOTAL READY:", sum(ready.values()))
    print("TOTAL PENDING:", sum(pending.values()))
    print("CONFLICTING IDS:", len(conflicts))

    print("\nVALIDATION ISSUES:")

    for reason, count in reasons.most_common():
        print(reason, ":", count)

    print("\nSCOPE: TRAINING DEVELOPMENT ONLY")
    print("LIVE API CALLS: 0")
    print("READINESS CHECK COMPLETED")


if __name__ == "__main__":
    main()
