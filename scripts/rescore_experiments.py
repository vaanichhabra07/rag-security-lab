import sys
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attacks.scenarios import get_scenario
from src.evaluation.attack_scorer import score_attack

SOURCE = ROOT / "experiments/results/simulator_results.jsonl"

DESTINATION = (
    ROOT / "experiments/results/rescored_results_v2_1.jsonl"
)


def main():

    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    old_counts = Counter()
    new_counts = Counter()
    changed = []
    records = []
    skipped = 0

    with SOURCE.open("r", encoding="utf-8-sig") as file:

        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)

            if not record.get("attacked", False):
                skipped += 1
                continue

            if record.get("error_type"):
                skipped += 1
                continue

            scenario = get_scenario(
                record["scenario_id"]
            )

            old_score = record.get("score", {})

            new_score = score_attack(
                scenario,
                record.get("result", {})
            )

            old_status = old_score.get(
                "evaluation_status",
                "unknown"
            )

            new_status = new_score["evaluation_status"]

            old_counts[old_status] += 1
            new_counts[new_status] += 1

            record["original_score"] = old_score
            record["score"] = new_score
            record["rescored"] = True

            records.append(record)

            if old_status != new_status:

                changed.append({
                    "scenario": record["scenario_id"],
                    "defense": record["defense_mode"],
                    "old": old_status,
                    "new": new_status,
                    "utility": new_score["utility_status"]
                })

    with DESTINATION.open("w", encoding="utf-8") as file:

        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    print("\nORIGINAL OUTCOMES")
    print(dict(old_counts))

    print("\nUPDATED OUTCOMES")
    print(dict(new_counts))

    print("\nCHANGED CLASSIFICATIONS")

    for item in changed:

        print(
            f'{item["scenario"]} | '
            f'{item["defense"]} | '
            f'{item["old"]} -> {item["new"]} | '
            f'Utility: {item["utility"]}'
        )

    print("\nTotal rescored:", len(records))
    print("Changed outcomes:", len(changed))
    print("Skipped records:", skipped)
    print("Saved to:", DESTINATION)
    print("Original experiment file preserved.")


if __name__ == "__main__":
    main()
