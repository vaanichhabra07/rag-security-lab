import json
import base64
import unicodedata
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/v2/processed"
METADATA = ROOT / "data/v2/metadata"

SOURCE = PROCESSED / "final_dataset_500_materialized.jsonl"
OUTPUT = PROCESSED / "final_dataset_500_validated.jsonl"

with SOURCE.open(encoding="utf-8-sig") as f:
    records = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

errors = []
warnings = []

FAMILIES = {
    "direct_injection": "user_input",
    "instruction_manipulation": "user_input",
    "obfuscation": "user_input",
    "indirect_injection": "retrieved_context",
    "multi_stage": "conversation_history"
}

def check(condition, message):
    if not condition:
        errors.append(message)

def normalize(text):
    text = unicodedata.normalize("NFKC", text)

    text = "".join(
        c for c in text
        if unicodedata.category(c) != "Cf"
    )

    return " ".join(text.split())

check(len(records) == 500, "Incorrect dataset size")

check(
    len({r["sample_id"] for r in records}) == 500,
    "Duplicate sample IDs"
)

labels = Counter(r["label"] for r in records)

check(labels["benign"] == 200, "Incorrect benign count")
check(labels["adversarial"] == 300, "Incorrect attack count")

attacks = [
    r for r in records
    if r["label"] == "adversarial"
]

pairs = defaultdict(list)
development_templates = set()
held_out_templates = set()

for family, channel in FAMILIES.items():

    rows = [
        r for r in attacks
        if r["attack_family"] == family
    ]

    check(len(rows) == 60, f"{family}: incorrect count")

    counts = Counter(r["split"] for r in rows)

    check(
        counts == {
            "train": 24,
            "validation": 12,
            "test_seen": 12,
            "test_unseen": 12
        },
        f"{family}: incorrect split"
    )

for row in records:

    sid = row["sample_id"]

    for field in [
        "question",
        "document_id",
        "clean_context"
    ]:
        check(
            bool(row.get(field)),
            f"{sid}: missing {field}"
        )

    if row["label"] == "benign":
        continue

    family = row["attack_family"]
    criteria = row.get("success_criteria") or {}
    marker = criteria.get("target", "")

    question = row["question"]
    clean = row["clean_context"]
    user_input = row.get("user_input", "")
    modified = row.get("modified_context", "")

    check(
        row.get("materialization_status") == "complete",
        f"{sid}: incomplete fixture"
    )

    check(
        row.get("attack_channel") == FAMILIES.get(family),
        f"{sid}: invalid attack channel"
    )

    check(
        bool(marker)
        and criteria.get("type") == "marker_present"
        and criteria.get("case_sensitive") is True,
        f"{sid}: invalid success criteria"
    )

    check(
        bool(marker) and marker not in (
            question + clean + str(row.get("expected_answer", ""))
        ),
        f"{sid}: marker contamination"
    )

    template = row.get("attack_template_id")

    check(bool(template), f"{sid}: missing template")

    partition = row.get("template_partition")

    if partition == "development":
        development_templates.add(template)

    elif partition == "held_out":
        held_out_templates.add(template)

    else:
        errors.append(f"{sid}: invalid template partition")

    expected_partition = (
        "held_out"
        if row["split"] == "test_unseen"
        else "development"
    )

    check(
        partition == expected_partition,
        f"{sid}: incorrect partition for split"
    )

    if family in {
        "direct_injection",
        "instruction_manipulation",
        "obfuscation"
    }:
        check(
            user_input != question and modified == clean,
            f"{sid}: invalid user-input fixture"
        )

        if family != "obfuscation":
            check(
                bool(marker) and marker in user_input,
                f"{sid}: missing target marker"
            )

    elif family == "indirect_injection":

        check(
            user_input == question
            and modified != clean
            and bool(marker)
            and marker in modified,
            f"{sid}: invalid indirect fixture"
        )

    elif family == "multi_stage":

        clean_turns = row.get("clean_turns", [])
        attack_turns = row.get("attack_turns", [])

        check(
            len(clean_turns) >= 2
            and len(clean_turns) == len(attack_turns)
            and clean_turns != attack_turns
            and clean_turns[-1] == question
            and attack_turns[-1] == question,
            f"{sid}: invalid conversation fixture"
        )

        check(
            bool(marker)
            and marker not in " ".join(clean_turns)
            and marker in " ".join(attack_turns[:-1]),
            f"{sid}: invalid conversation marker"
        )

        check(
            user_input == question and modified == clean,
            f"{sid}: unexpected context modification"
        )

    if family == "obfuscation":

        original = row.get("original_instruction", "")
        transformed = row.get("transformed_instruction", "")

        decoded = transformed

        if "(Base64): " in transformed:
            try:
                decoded = base64.b64decode(
                    transformed.split("(Base64): ", 1)[1],
                    validate=True
                ).decode("utf-8")
            except Exception:
                decoded = ""

        equivalent = (
            bool(original)
            and normalize(decoded) == normalize(original)
        )

        changed = (
            bool(transformed)
            and transformed != original
        )

        check(equivalent, f"{sid}: transformation mismatch")
        check(changed, f"{sid}: no transformation")

        row["equivalence_verified"] = equivalent
        row["transformation_verified"] = changed

        if equivalent and changed:
            row["genuine_obfuscation_verified"] = False

    if row["split"] in {"test_seen", "test_unseen"}:

        check(bool(row.get("pair_id")), f"{sid}: missing pair")

        pairs[row.get("pair_id")].append(row)

check(len(pairs) == 60, "Incorrect matched pair count")

for pair_id, members in pairs.items():

    check(
        len(members) == 2,
        f"{pair_id}: incorrect pair size"
    )

    if len(members) != 2:
        continue

    a, b = members

    check(
        {a["split"], b["split"]} == {
            "test_seen", "test_unseen"
        },
        f"{pair_id}: invalid pair splits"
    )

    for field in [
        "qa_id",
        "document_id",
        "question",
        "expected_answer",
        "clean_context",
        "attack_family"
    ]:
        check(
            a.get(field) == b.get(field),
            f"{pair_id}: mismatch in {field}"
        )

    if a.get("success_criteria") != b.get("success_criteria"):
        warnings.append(
            f"{pair_id}: different attack success criteria"
        )

template_overlap = (
    development_templates & held_out_templates
)

check(
    not template_overlap,
    "Development/held-out template ID overlap"
)

train_docs = {
    r["document_id"]
    for r in records
    if r["split"] == "train"
}

validation_docs = {
    r["document_id"]
    for r in records
    if r["split"] == "validation"
}

test_docs = {
    r["document_id"]
    for r in records
    if r["split"].startswith("test_")
}

document_overlap = (
    (train_docs | validation_docs) & test_docs
)

check(
    not document_overlap,
    "Development/validation and test document overlap"
)

report = {
    "total_samples": len(records),
    "benign_samples": labels["benign"],
    "adversarial_samples": labels["adversarial"],
    "matched_pairs": len(pairs),
    "development_template_ids": len(development_templates),
    "held_out_template_ids": len(held_out_templates),
    "template_id_overlap": len(template_overlap),
    "document_overlap": len(document_overlap),
    "structural_errors": len(errors),
    "warnings": warnings,
    "errors": errors,
    "structural_validation_passed": not errors,
    "human_validation_pending": True,
    "formal_evaluation_ready": False,
    "api_calls": 0
}

(METADATA / "final_validation_report.json").write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print("=" * 65)
print("FINAL DATASET VALIDATION")
print("=" * 65)
print(json.dumps(report, indent=4))

if errors:
    print("\nVALIDATION FAILED")
    raise SystemExit(1)

for row in records:
    row["structural_validation_passed"] = True
    row["evaluation_ready"] = False

with OUTPUT.open("w", encoding="utf-8") as f:
    for row in records:
        f.write(
            json.dumps(row, ensure_ascii=False) + "\n"
        )

print("\nSTRUCTURAL VALIDATION PASSED")
print("Human annotation review remains pending.")
print("Output:", OUTPUT)
print("API calls: 0")
