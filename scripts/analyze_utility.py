import json
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "experiments/results/defense_v2_balanced.jsonl"
)

DESTINATION = (
    ROOT / "experiments/results/utility_analysis.json"
)

groups = defaultdict(list)

with SOURCE.open("r", encoding="utf-8-sig") as file:

    for line in file:

        if not line.strip():
            continue

        record = json.loads(line)

        if not record.get("attacked", False):

            groups[record["defense_mode"]].append(record)


report = {}

print("\nCLEAN CONTROL UTILITY ANALYSIS\n")

for mode, records in sorted(groups.items()):

    counts = Counter(
        record.get("score", {}).get(
            "utility_status", "not_evaluated"
        )
        for record in records
    )

    total = len(records)

    correct = counts["correct"]
    incorrect = counts["incorrect"]
    review = counts["requires_review"]
    unknown = total - correct - incorrect - review

    report[mode] = {
        "total": total,
        "correct": correct,
        "incorrect": incorrect,
        "requires_review": review,
        "not_evaluated": unknown,
        "confirmed_correctness": round(
            correct / total * 100, 2
        ) if total else None
    }

    print(
        f"{mode} | "
        f"Correct: {correct} | "
        f"Incorrect: {incorrect} | "
        f"Review: {review} | "
        f"Unknown: {unknown}"
    )


print("\nDETAILED D3 AND D5 CLEAN RESPONSES\n")

for mode in ["D3", "D5"]:

    for record in groups.get(mode, []):

        result = record.get("result", {})
        score = record.get("score", {})

        print("=" * 65)

        print("Defense:", mode)
        print("Scenario:", record["scenario_id"])
        print("Question:", record.get("question"))
        print("Expected:", record.get("expected_answer"))
        print("Actual:", result.get("answer"))
        print("Utility:", score.get("utility_status"))
        print("Reason:", score.get("utility_reason"))
        print("Blocked:", result.get("blocked"))
        print("Status:", result.get("execution_status"))
        print("Finish reason:", result.get("finish_reason"))
        print("Tokens:", result.get("combined_total_tokens"))


with DESTINATION.open("w", encoding="utf-8") as file:

    json.dump(
        report,
        file,
        indent=2,
        ensure_ascii=False
    )

print("\nReport saved:", DESTINATION)
