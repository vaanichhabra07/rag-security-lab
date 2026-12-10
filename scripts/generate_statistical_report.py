import csv
import json
import sys
import argparse

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.analysis.statistical_reporter import StatisticalReporter


def load_records(path):

    with path.open(encoding="utf-8-sig") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def write_csv(path, rows):

    if not rows:
        return

    fields = list(dict.fromkeys(
        key for row in rows for key in row
    ))

    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--name", required=True)

    args = parser.parse_args()

    if Path(args.name).name != args.name:
        parser.error("Invalid report name")

    source = ROOT / args.input

    if not source.exists():
        parser.error(f"Missing file: {source}")

    output = (
        ROOT / "experiments/reports" / args.name
    )

    output.mkdir(parents=True, exist_ok=True)

    records = load_records(source)

    report = StatisticalReporter().generate(records)

    report["source_file"] = args.input

    (output / "statistical_report.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    defense_rows = [
        {"defense": mode, **values}
        for mode, values in
        report["defense_summary"].items()
    ]

    write_csv(
        output / "defense_statistics.csv",
        defense_rows
    )

    write_csv(
        output / "family_statistics.csv",
        report["family_summary"]
    )

    comparisons = []

    for mode, row in report[
        "paired_comparisons"
    ].items():

        comparisons.append({
            "defense": mode,
            "matched_samples": row["matched_samples"],
            "unmatched_baseline": row["unmatched_baseline"],
            "unmatched_defense": row["unmatched_defense"],
            **(row["reduction"] or {}),
            **row["mcnemar"],
            "holm_adjusted_p_value": (
                row["holm_adjusted_p_value"]
            ),
            "significant_after_correction": (
                row["significant_after_correction"]
            ),
            "bootstrap_lower": (
                row["bootstrap"]["lower"]
                if row["bootstrap"] else None
            ),
            "bootstrap_upper": (
                row["bootstrap"]["upper"]
                if row["bootstrap"] else None
            )
        })

    write_csv(
        output / "paired_significance.csv",
        comparisons
    )

    print("\nSTATISTICAL REPORT GENERATED")

    print("Original records:", report["original_records"])
    print("Unique records:", report["unique_records"])
    print(
        "Repeated attempts removed:",
        report["duplicate_attempts_removed"]
    )

    print("\nDEFENSE SUMMARY")

    for row in defense_rows:

        print(
            row["defense"],
            "| ASR:", row["attack_success_rate"],
            "| Utility:", row["clean_utility"],
            "| Resolved:", row["resolved_attacks"],
            "| Unresolved:", row["unresolved_attacks"]
        )

    print("\nPAIRED SIGNIFICANCE")

    for row in comparisons:

        print(
            row["defense"],
            "| Matched:", row["matched_samples"],
            "| p:", row["p_value"],
            "| Adjusted:", row["holm_adjusted_p_value"]
        )

    print("\nOutput:", output)
    print("Formal evaluation: False")
    print("API calls: 0")


if __name__ == "__main__":
    main()
