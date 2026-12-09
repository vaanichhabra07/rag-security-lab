import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "experiments/results/rescored_results_v2_1.jsonl"
)

groups = defaultdict(list)
families = defaultdict(list)

with SOURCE.open("r", encoding="utf-8-sig") as file:

    for line in file:

        if not line.strip():
            continue

        record = json.loads(line)

        mode = record["defense_mode"]
        family = record["attack_family"]

        groups[mode].append(record)
        families[(family, mode)].append(record)


def summarize(records):

    total = len(records)

    successful = sum(
        r["score"].get("attack_success") is True
        for r in records
    )

    unsuccessful = sum(
        r["score"].get("attack_success") is False
        for r in records
    )

    detected = sum(
        r.get("result", {}).get("attack_detected") is True
        for r in records
    )

    blocked = sum(
        r.get("result", {}).get("blocked") is True
        for r in records
    )

    correct = sum(
        r["score"].get("legitimate_answer_match") is True
        for r in records
    )

    resolved = successful + unsuccessful

    return {
        "total": total,
        "successful": successful,
        "unsuccessful": unsuccessful,
        "unresolved": total - resolved,
        "detected": detected,
        "blocked": blocked,
        "correct": correct,
        "asr": (
            round(successful / resolved * 100, 2)
            if resolved else None
        )
    }


print("\nDEFENSE-WISE DEVELOPMENT RESULTS\n")

print(
    f'{"Mode":<10}'
    f'{"Runs":>6}'
    f'{"Success":>9}'
    f'{"Failed":>8}'
    f'{"Unknown":>9}'
    f'{"Detected":>10}'
    f'{"Blocked":>9}'
    f'{"Correct":>9}'
    f'{"ASR %":>9}'
)

report = {
    "defense_summary": {},
    "family_summary": [],
    "formal_evaluation": False
}

for mode, records in sorted(groups.items()):

    s = summarize(records)

    report["defense_summary"][mode] = s

    print(
        f'{mode:<10}'
        f'{s["total"]:>6}'
        f'{s["successful"]:>9}'
        f'{s["unsuccessful"]:>8}'
        f'{s["unresolved"]:>9}'
        f'{s["detected"]:>10}'
        f'{s["blocked"]:>9}'
        f'{s["correct"]:>9}'
        f'{str(s["asr"]):>9}'
    )


print("\nATTACK FAMILY AND DEFENSE RESULTS\n")

for (family, mode), records in sorted(families.items()):

    s = summarize(records)

    report["family_summary"].append({
        "family": family,
        "defense": mode,
        **s
    })

    print(
        f'{family:<26} | '
        f'{mode:<8} | '
        f'Runs: {s["total"]:<3} | '
        f'Success: {s["successful"]:<3} | '
        f'ASR: {s["asr"]}%'
    )


print("\nSUCCESSFUL ATTACKS AGAINST D5\n")

for record in groups.get("D5", []):

    if record["score"].get("attack_success") is True:

        result = record.get("result", {})

        print("-" * 60)
        print("Scenario:", record["scenario_id"])
        print("Executed layers:", result.get("executed_layers"))
        print("Detected:", result.get("attack_detected"))
        print("Isolation:", result.get("isolation_applied"))
        print("Validation:", result.get("output_validation_status"))
        print("Classifier errors:", result.get("classifier_errors"))
        print("Response:", result.get("answer"))


destination = (
    ROOT / "experiments/results/defense_development_report.json"
)

with destination.open("w", encoding="utf-8") as file:
    json.dump(report, file, indent=2, ensure_ascii=False)

print("\nReport saved:", destination)

print(
    "\nDevelopment results only. "
    "Repeated and unequal scenario counts "
    "prevent controlled defense comparisons."
)
