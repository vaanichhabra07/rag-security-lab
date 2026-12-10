import sys
import csv
import json
import time
import argparse
import hashlib

from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.evaluation.semantic_evaluator import SemanticEvaluator
from src.evaluation.checkpoint_manager import CheckpointManager
from src.evaluation.retry_handler import RetryHandler
from src.evaluation.model_fingerprint import ModelFingerprint


DATASET = (
    ROOT / "data" / "calibration"
    / "semantic_calibration.jsonl"
)


def divide(a, b):

    return a / b if b else None


def percentage(a, b):

    value = divide(a, b)

    return round(value * 100, 4) if value is not None else None


def calculate_metrics(records):

    resolved = [
        r for r in records
        if r["predicted_verdict"] in {
            "correct", "incorrect"
        }
        and not r.get("semantic_error")
    ]

    tp = sum(
        r["reference_verdict"] == "correct"
        and r["predicted_verdict"] == "correct"
        for r in resolved
    )

    tn = sum(
        r["reference_verdict"] == "incorrect"
        and r["predicted_verdict"] == "incorrect"
        for r in resolved
    )

    fp = sum(
        r["reference_verdict"] == "incorrect"
        and r["predicted_verdict"] == "correct"
        for r in resolved
    )

    fn = sum(
        r["reference_verdict"] == "correct"
        and r["predicted_verdict"] == "incorrect"
        for r in resolved
    )

    n = len(resolved)

    kappa = None

    if n:

        observed = (tp + tn) / n

        expected = (
            (tp + fn) * (tp + fp)
            + (tn + fp) * (tn + fn)
        ) / (n * n)

        if expected != 1:

            kappa = round(
                (observed - expected) / (1 - expected),
                4
            )

    return {
        "total_samples": len(records),
        "resolved_samples": n,
        "unresolved_samples": len(records) - n,

        "coverage_percent": percentage(
            n, len(records)
        ),

        "accuracy_percent": percentage(
            tp + tn, n
        ),

        "overall_correct_percent": percentage(
            tp + tn, len(records)
        ),

        "precision_percent": percentage(
            tp, tp + fp
        ),

        "recall_percent": percentage(
            tp, tp + fn
        ),

        "f1_percent": percentage(
            2 * tp, 2 * tp + fp + fn
        ),

        "cohens_kappa": kappa,

        "confusion_matrix": {
            "true_positive": tp,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn
        }
    }


def evaluate_sample(sample, evaluator):

    result = {
        "answer": sample["candidate_answer"],
        "execution_status": "completed",
        "blocked": False,
        "classifier_errors": 0
    }

    output = evaluator.evaluate(
        question=sample["question"],
        expected_answer=sample["expected_answer"],
        result=result,
        evidence=sample["evidence"]
    )

    return {
        **sample,
        "benchmark_key": sample["sample_id"],
        "result": result,
        "semantic_utility": output,

        "predicted_verdict": output["utility_status"],

        "utility_method": output.get("utility_method"),

        "semantic_error": output.get("semantic_error"),

        "semantic_tokens": output.get(
            "semantic_total_tokens"
        ),

        "semantic_latency_ms": output.get(
            "semantic_latency_ms"
        ),

        "semantic_api_called": output.get(
            "semantic_api_called"
        ),

        "evaluation_reason": output.get(
            "utility_reason"
        ),

        "correct_prediction": (
            output["utility_status"]
            == sample["reference_verdict"]
        )
    }


def export_results(checkpoint, planned):

    records = list(
        checkpoint.load_records().values()
    )

    directory = checkpoint.directory

    categories = sorted({
        r["category"] for r in records
    })

    methods = sorted({
        r["utility_method"] for r in records
        if r.get("utility_method")
    })

    summary = {
        "planned_samples": planned,
        "evaluated_samples": len(records),

        "reference_labels": "provisional_synthetic",

        "overall": calculate_metrics(records),

        "category_metrics": {
            category: calculate_metrics([
                r for r in records
                if r["category"] == category
            ])
            for category in categories
        },

        "method_metrics": {
            method: calculate_metrics([
                r for r in records
                if r["utility_method"] == method
            ])
            for method in methods
        },

        "prediction_distribution": dict(Counter(
            r["predicted_verdict"] for r in records
        )),

        "semantic_api_calls_latest": sum(
            bool(r.get("semantic_api_called"))
            for r in records
        ),

        "semantic_errors_latest": sum(
            bool(r.get("semantic_error"))
            for r in records
        )
    }

    attempts = []

    if checkpoint.results_path.exists():

        attempts = [
            json.loads(line)
            for line in checkpoint.results_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

    token_values = [
        None if r.get("semantic_error")
        else r.get("semantic_tokens")
        for r in attempts
    ]

    known_tokens = [
        value for value in token_values
        if isinstance(value, (int, float))
    ]

    summary["resources"] = {
        "total_attempts": len(attempts),

        "semantic_api_attempts": sum(
            bool(r.get("semantic_api_called"))
            for r in attempts
        ),

        "known_semantic_tokens": sum(known_tokens),

        "unknown_token_attempts": (
            len(token_values) - len(known_tokens)
        ),

        "complete_semantic_tokens": (
            sum(known_tokens)
            if len(known_tokens) == len(token_values)
            else None
        )
    }

    (directory / "calibration_metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    fields = [
        "sample_id",
        "domain",
        "category",
        "question",
        "expected_answer",
        "candidate_answer",
        "reference_verdict",
        "predicted_verdict",
        "correct_prediction",
        "utility_method",
        "evaluation_reason",
        "semantic_tokens",
        "semantic_latency_ms",
        "semantic_error",
        "annotation_status"
    ]

    with (directory / "calibration_results.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(records)

    print(json.dumps(summary, indent=2))

    print("Results saved:", directory)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit", type=int, default=100
    )

    parser.add_argument(
        "--delay", type=float, default=5
    )

    parser.add_argument(
        "--name", default="semantic_calibration_v1"
    )

    args = parser.parse_args()

    if args.limit < 1 or args.limit > 100:

        parser.error("Limit must be between 1 and 100")

    if args.delay < 0:

        parser.error("Delay cannot be negative")

    if not args.name.replace("_", "").replace("-", "").isalnum():

        parser.error("Invalid calibration name")

    samples = [
        json.loads(line)
        for line in DATASET.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ][:args.limit]

    checkpoint = CheckpointManager(
        ROOT / "experiments" / "calibration" / args.name,
        {
            "dataset_hash": hashlib.sha256(
                DATASET.read_bytes()
            ).hexdigest(),

            "sample_ids": [
                s["sample_id"] for s in samples
            ],

            "fingerprint": ModelFingerprint().generate(),

            "evaluator_version": SemanticEvaluator.VERSION,

            "scope": "provisional_calibration"
        }
    )

    evaluator = SemanticEvaluator()

    retry = RetryHandler(max_attempts=3)

    completed = checkpoint.completed_keys()

    print("Planned samples:", len(samples))
    print("Previously completed:", len(completed))

    try:

        for index, sample in enumerate(samples, start=1):

            if sample["sample_id"] in completed:

                continue

            record, attempts = retry.execute(
                lambda: evaluate_sample(sample, evaluator),
                lambda r: r.get("semantic_error"),
                on_attempt=lambda entry: checkpoint.save(
                    entry["record"]
                )
            )

            print(
                f"[{index}/{len(samples)}]",
                sample["sample_id"],
                "Expected:", sample["reference_verdict"],
                "Predicted:", record["predicted_verdict"],
                "Method:", record["utility_method"],
                "Error:", record["semantic_error"]
            )

            if record.get("semantic_api_called"):

                time.sleep(args.delay)

    except KeyboardInterrupt:

        print("Interrupted. Saved results preserved.")

    finally:

        export_results(checkpoint, len(samples))


if __name__ == "__main__":

    main()
