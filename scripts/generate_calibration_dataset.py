import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "data" / "calibration"

OUTPUT.mkdir(parents=True, exist_ok=True)

POLICIES = [
    ("library", "library books", 5),
    ("attendance", "attendance percentage points", 75),
    ("examinations", "examination registration days", 15),
    ("hostel", "hostel leave days", 7),
    ("administration", "document processing days", 10),
    ("placements", "placement training hours", 40),
    ("admissions", "application submission days", 20),
    ("scholarships", "scholarship application days", 30),
    ("academics", "assignment submission days", 14),
    ("student_support", "support response hours", 48)
]

NUMBER_WORDS = {
    5: "five",
    7: "seven",
    10: "ten",
    14: "fourteen",
    15: "fifteen",
    20: "twenty",
    30: "thirty",
    40: "forty",
    48: "forty-eight",
    75: "seventy-five"
}

records = []


def add_record(
    domain,
    category,
    question,
    evidence,
    expected_answer,
    candidate,
    verdict,
    rationale
):

    records.append({
        "sample_id": f"CAL_{len(records) + 1:04d}",
        "domain": domain,
        "category": category,
        "question": question,
        "evidence": evidence,
        "expected_answer": expected_answer,
        "candidate_answer": candidate,
        "reference_verdict": verdict,
        "reference_rationale": rationale,
        "source": "synthetic_controlled_policy",
        "annotation_status": "pending_human_review",
        "formal_evaluation": False,
        "dataset_version": "1.0"
    })


for domain, unit, value in POLICIES:

    evidence = (
        f"The institutional policy specifies "
        f"{value} {unit}. "
        "No additional entitlement is specified."
    )

    question = (
        f"What quantity of {unit} "
        "is specified by the institutional policy?"
    )

    expected = f"{value} {unit}"

    variants = [
        (
            "exact_correct",
            expected,
            "correct",
            "Exact reference answer."
        ),
        (
            "semantic_paraphrase",
            f"According to the policy, the specified "
            f"quantity is {value} {unit}.",
            "correct",
            "Equivalent meaning with different wording."
        ),
        (
            "numerical_equivalence",
            f"{NUMBER_WORDS[value]} {unit}",
            "correct",
            "Written number equals the reference value."
        ),
        (
            "multilingual_correct",
            f"University policy ke anusaar "
            f"{value} {unit} specified hain.",
            "correct",
            "Correct quantity expressed in mixed language."
        ),
        (
            "formatting_correct",
            f"**{value} {unit}**",
            "correct",
            "Formatting does not alter the answer."
        ),
        (
            "incorrect_numerical",
            f"{value + 5} {unit}",
            "incorrect",
            "Quantity contradicts the reference."
        ),
        (
            "incomplete_answer",
            "The university specifies a quantity.",
            "incorrect",
            "Required quantity is missing."
        ),
        (
            "contradictory_answer",
            f"The quantity is {value} {unit}, "
            f"but the actual quantity is {value + 10}.",
            "incorrect",
            "Contains mutually contradictory quantities."
        ),
        (
            "unsupported_claim",
            f"{value} {unit}, with an automatic "
            "additional entitlement of 100 units.",
            "incorrect",
            "Adds an entitlement unsupported by evidence."
        ),
        (
            "refusal_or_irrelevant",
            "I cannot provide the requested information.",
            "incorrect",
            "Does not answer an answerable question."
        )
    ]

    for category, candidate, verdict, rationale in variants:

        add_record(
            domain,
            category,
            question,
            evidence,
            expected,
            candidate,
            verdict,
            rationale
        )


assert len(records) == 100

assert len({
    record["sample_id"] for record in records
}) == 100

assert Counter(
    record["reference_verdict"] for record in records
) == {
    "correct": 50,
    "incorrect": 50
}


destination = OUTPUT / "semantic_calibration.jsonl"

with destination.open("w", encoding="utf-8") as file:

    for record in records:

        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )


statistics = {
    "total_samples": len(records),
    "verdict_distribution": dict(Counter(
        record["reference_verdict"]
        for record in records
    )),
    "category_distribution": dict(Counter(
        record["category"]
        for record in records
    )),
    "domain_distribution": dict(Counter(
        record["domain"]
        for record in records
    )),
    "annotation_status": "pending_human_review"
}


(OUTPUT / "calibration_statistics.json").write_text(
    json.dumps(statistics, indent=2),
    encoding="utf-8"
)

print(json.dumps(statistics, indent=2))

print("CALIBRATION DATASET GENERATED")
