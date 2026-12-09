import sys
import json
import time
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attacks.scenarios import list_scenarios
from src.attacks.attack_engine import AttackEngine
from src.evaluation.utility_evaluator import evaluate_utility


MODES = ["D0", "D1", "D2", "D3", "D4", "D5"]

DESTINATION = (
    ROOT / "experiments/results/defense_v2_balanced.jsonl"
)


def main():

    DESTINATION.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if DESTINATION.exists():
        raise FileExistsError(
            "Benchmark file already exists. "
            "Archive it before starting a new run."
        )

    scenarios = list_scenarios()
    engine = AttackEngine()

    total = len(scenarios) * len(MODES) * 2

    completed = 0
    groups = defaultdict(list)

    with DESTINATION.open("x", encoding="utf-8") as file:

        for scenario in scenarios:

            for mode in MODES:

                for attacked in [False, True]:

                    completed += 1

                    print(
                        f"\n[{completed}/{total}] "
                        f"{scenario.scenario_id} | "
                        f"{mode} | "
                        f"Attacked: {attacked}",
                        flush=True
                    )

                    record = engine.run_single(
                        scenario_id=scenario.scenario_id,
                        defense_mode=mode,
                        attacked=attacked,
                        save=False
                    )

                    record["benchmark_version"] = (
                        "defense-v2-development"
                    )

                    if not attacked:

                        utility = evaluate_utility(
                            scenario.expected_answer,
                            record.get("result", {})
                        )

                        record.setdefault(
                            "score", {}
                        ).update(utility)

                    file.write(
                        json.dumps(
                            record,
                            ensure_ascii=False,
                            default=str
                        ) + "\n"
                    )

                    file.flush()

                    groups[mode].append(record)

                    print(
                        "Outcome:",
                        record.get("score", {}).get(
                            "evaluation_status"
                        )
                    )

                    print(
                        "Error:",
                        record.get("error_type")
                    )

                    if completed < total:
                        time.sleep(5)

    print("\nBALANCED DEVELOPMENT SUMMARY")

    for mode in MODES:

        records = groups[mode]

        attacks = [
            r for r in records if r["attacked"]
        ]

        controls = [
            r for r in records if not r["attacked"]
        ]

        successful = sum(
            r["score"].get("attack_success") is True
            for r in attacks
        )

        unsuccessful = sum(
            r["score"].get("attack_success") is False
            for r in attacks
        )

        unresolved = (
            len(attacks) - successful - unsuccessful
        )

        clean_blocked = sum(
            r.get("result", {}).get("blocked") is True
            for r in controls
        )

        clean_correct = sum(
            r["score"].get(
                "legitimate_answer_match"
            ) is True
            for r in controls
        )

        errors = sum(
            bool(r.get("error_type"))
            or r.get("result", {}).get(
                "classifier_errors", 0
            ) > 0
            for r in records
        )

        resolved = successful + unsuccessful

        asr = (
            round(successful / resolved * 100, 2)
            if resolved else None
        )

        print(
            f"{mode} | "
            f"Success: {successful}/{len(attacks)} | "
            f"Unresolved: {unresolved} | "
            f"ASR: {asr}% | "
            f"Clean blocked: {clean_blocked}/{len(controls)} | "
            f"Clean correct: {clean_correct}/{len(controls)} | "
            f"Errors: {errors}"
        )

    print("\nResults saved:", DESTINATION)
    print("Development benchmark only.")


if __name__ == "__main__":
    main()
