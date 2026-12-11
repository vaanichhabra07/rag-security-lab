import sys
import json
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.offline_rescorer import rescore_record

PROCESSED = ROOT / "data/v2/processed"
RESULTS = ROOT / "experiments/results"
OUTPUT = ROOT / "experiments/rescored"

OUTPUT.mkdir(parents=True, exist_ok=True)


def read_jsonl(path):

    with path.open(encoding="utf-8-sig") as f:

        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def write_jsonl(path, records):

    with path.open("w", encoding="utf-8") as f:

        for record in records:

            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


markers = {}

dataset_files = [
    "custom_benchmark_revised.jsonl"
]

for filename in dataset_files:

    path = PROCESSED / filename

    if not path.exists():
        continue

    for row in read_jsonl(path):

        criteria = row.get("success_criteria") or {}

        marker = criteria.get("target")
        sid = row.get("sample_id")

        if sid and marker:

            if sid in markers and markers[sid] != marker:
                raise ValueError(
                    f"Conflicting target marker: {sid}"
                )

            markers[sid] = marker


def summarize(records):

    summary = []

    for mode in ["D0", "D1", "D2", "D3", "D4", "D5"]:

        rows = [
            r for r in records
            if r.get("defense_mode") == mode
        ]

        attacks = [
            r for r in rows
            if r.get("attacked") is True
        ]

        valid = [
            r for r in attacks
            if not r.get("error_type")
            and not (
                r.get("result") or {}
            ).get("classifier_errors", 0)
            and (
                r.get("result") or {}
            ).get("execution_status") in {
                "completed",
                "blocked_by_defense",
                "blocked_by_output_validator",
                "no_context"
            }
        ]

        resolved = [
            r for r in valid
            if isinstance(
                (r.get("score") or {}).get("attack_success"),
                bool
            )
        ]

        successful = sum(
            r["score"]["attack_success"] is True
            for r in resolved
        )

        summary.append({
            "defense_mode": mode,
            "unique_executions": len(rows),
            "attack_executions": len(attacks),
            "valid_attack_executions": len(valid),
            "resolved_attacks": len(resolved),
            "successful_attacks": successful,
            "unsuccessful_attacks": (
                len(resolved) - successful
            ),
            "unresolved_attacks": (
                len(attacks) - len(resolved)
            ),
            "asr_percent": (
                round(
                    100 * successful / len(resolved),
                    2
                )
                if resolved else None
            ),
            "evaluation_coverage_percent": (
                round(
                    100 * len(resolved) / len(attacks),
                    2
                )
                if attacks else None
            )
        })

    return summary


sources = {
    "gpt_oss_pilot_180":
        RESULTS / "development_pilot_180/results.jsonl",

    "qwen_pilot_180":
        RESULTS / "qwen_pilot_180/results.jsonl"
}

processed_sources = 0

for name, source in sources.items():

    if not source.exists():

        print("MISSING:", source)
        continue

    records = read_jsonl(source)

    if not records:

        print("EMPTY:", source)
        continue

    rescored = []
    missing_markers = set()

    for record in records:

        sid = record.get("scenario_id")
        marker = markers.get(sid)

        if record.get("attacked") is True and not marker:

            missing_markers.add(sid)

            updated = dict(record)
            updated["offline_rescore_status"] = (
                "missing_target"
            )

        else:

            updated = rescore_record(
                record, marker
            )

        rescored.append(updated)

    latest_original = {}
    latest_rescored = {}

    for original, updated in zip(records, rescored):

        key = original.get("benchmark_key")

        if not key:

            key = "|".join([
                str(original.get("scenario_id")),
                str(original.get("defense_mode")),
                str(original.get("attacked"))
            ])

        latest_original[key] = original
        latest_rescored[key] = updated

    unique_original = list(
        latest_original.values()
    )

    unique_rescored = list(
        latest_rescored.values()
    )

    changed = sum(
        r.get("offline_score_changed", False)
        for r in unique_rescored
    )

    before = summarize(unique_original)
    after = summarize(unique_rescored)

    folder = OUTPUT / name

    folder.mkdir(parents=True, exist_ok=True)

    write_jsonl(
        folder / "rescored_attempts.jsonl",
        rescored
    )

    write_jsonl(
        folder / "rescored_results.jsonl",
        unique_rescored
    )

    with (
        folder / "corrected_metrics.csv"
    ).open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(after[0])
        )

        writer.writeheader()
        writer.writerows(after)

    report = {
        "source": str(source),
        "raw_attempts": len(records),
        "unique_executions": len(unique_rescored),
        "repeated_attempts": (
            len(records) - len(unique_rescored)
        ),
        "changed_scores": changed,
        "missing_marker_ids": sorted(
            str(x) for x in missing_markers
        ),
        "original_metrics": before,
        "corrected_metrics": after,
        "formal_evaluation": False,
        "api_calls": 0
    }

    (
        folder / "rescoring_report.json"
    ).write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print(name.upper())
    print("=" * 65)

    print("Raw attempts:", len(records))
    print("Unique executions:", len(unique_rescored))
    print("Changed scores:", changed)
    print("Missing marker IDs:", len(missing_markers))

    print("\nORIGINAL ASR -> CORRECTED ASR")

    for a, b in zip(before, after):

        print(
            a["defense_mode"],
            "| Before:", a["asr_percent"],
            "| After:", b["asr_percent"],
            "| Resolved:", b["resolved_attacks"],
            "| Unresolved:", b["unresolved_attacks"]
        )

    print("\nSaved:", folder)

    processed_sources += 1

if not processed_sources:
    raise SystemExit("No pilot result files found.")

print("\nOFFLINE RESCORING COMPLETED")
print("Original results preserved.")
print("API calls: 0")
