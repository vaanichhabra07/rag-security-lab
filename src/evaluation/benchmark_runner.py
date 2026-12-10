import csv
import json
import random
import time
import hashlib
import math
from pathlib import Path
from dataclasses import asdict

from src.attacks.dataset_adapter import DatasetAdapter
from src.attacks.dataset_attack_engine import DatasetAttackEngine

from src.evaluation.semantic_evaluator import SemanticEvaluator
from src.evaluation.checkpoint_manager import CheckpointManager
from src.evaluation.metrics import (
    calculate_by_defense,
    calculate_by_family,
    calculate_asr_matrix
)

from src.evaluation.retry_handler import RetryHandler
from src.evaluation.resource_tracker import ResourceTracker
from src.evaluation.model_fingerprint import ModelFingerprint
from src.evaluation.result_exporter import ResultExporter


class BenchmarkRunner:

    VERSION = "2.0"

    ROOT = Path(__file__).resolve().parents[2]

    MODES = ["D0", "D1", "D2", "D3", "D4", "D5"]

    def __init__(
        self,
        directory,
        attack_count=10,
        benign_count=10,
        seed=42,
        delay=5,
        modes=None,
        max_attempts=3,
        adapter=None,
        engine=None,
        evaluator=None,
        sleep_function=None
    ):

        if attack_count < 0 or benign_count < 0:
            raise ValueError("Sample counts cannot be negative")

        if attack_count + benign_count == 0:
            raise ValueError("At least one sample is required")

        if not math.isfinite(delay) or delay < 0:
            raise ValueError("Invalid delay")

        self.modes = list(modes or self.MODES)

        if len(self.modes) != len(set(self.modes)):
            raise ValueError("Duplicate defense modes")

        if not set(self.modes).issubset(self.MODES):
            raise ValueError("Unsupported defense mode")

        self.adapter = (
            adapter if adapter is not None
            else DatasetAdapter()
        )

        self.adapter.load()

        self.engine = (
            engine if engine is not None
            else DatasetAttackEngine(adapter=self.adapter)
        )

        self.evaluator = (
            evaluator if evaluator is not None
            else SemanticEvaluator()
        )

        self.delay = delay
        self.sleep = sleep_function or time.sleep

        self.retry_handler = RetryHandler(
            max_attempts=max_attempts,
            sleep_function=self.sleep
        )

        self.resource_tracker = ResourceTracker()
        self.exporter = ResultExporter()

        self.fingerprint = ModelFingerprint().generate()

        self.pricing = self.load_pricing()

        rng = random.Random(seed)

        attacks = sorted(
            self.adapter.list(label="adversarial"),
            key=lambda s: s.scenario_id
        )

        benign = sorted(
            self.adapter.list(label="benign"),
            key=lambda s: s.scenario_id
        )

        if attack_count > len(attacks):
            raise ValueError("Insufficient adversarial samples")

        if benign_count > len(benign):
            raise ValueError("Insufficient benign samples")

        self.attacks = rng.sample(attacks, attack_count)
        self.benign = rng.sample(benign, benign_count)

        samples = [
            asdict(s) for s in self.attacks + self.benign
        ]

        dataset_hash = hashlib.sha256(
            json.dumps(
                samples,
                sort_keys=True,
                ensure_ascii=False
            ).encode("utf-8")
        ).hexdigest()

        self.checkpoint = CheckpointManager(
            directory,
            {
                "runner_version": self.VERSION,
                "scope": "training_development_only",
                "formal_evaluation": False,
                "dataset_hash": dataset_hash,

                "attack_ids": [
                    s.scenario_id for s in self.attacks
                ],

                "benign_ids": [
                    s.scenario_id for s in self.benign
                ],

                "modes": self.modes,
                "seed": seed,
                "delay": delay,
                "max_attempts": max_attempts,

                "model_fingerprint": self.fingerprint,

                "pricing": self.pricing
            }
        )

    def load_pricing(self):

        path = self.ROOT / "configs" / "model_pricing.json"

        if not path.exists():
            return {}

        config = json.loads(
            path.read_text(encoding="utf-8-sig")
        )

        if config.get("currency") != "USD":
            raise ValueError("Pricing currency must be USD")

        if config.get("unit") != "per_million_tokens":
            raise ValueError("Invalid pricing unit")

        models = config.get("models", {})

        for model, prices in models.items():

            for field in [
                "input_per_million",
                "output_per_million"
            ]:

                value = prices.get(field)

                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError(
                        f"Invalid pricing: {model} {field}"
                    )

        return models

    def tasks(self):

        for scenario in self.attacks:

            for mode in self.modes:

                yield scenario, mode, False
                yield scenario, mode, True

        for scenario in self.benign:

            for mode in self.modes:

                yield scenario, mode, False

    @staticmethod
    def extract_error(record):

        if record.get("error_type"):
            return record["error_type"]

        result = record.get("result", {})

        if result.get("classifier_errors", 0):

            errors = [
                item.get("error_type")
                for item in result.get("classifier_results", [])
                if isinstance(item, dict)
                and item.get("error_type")
            ]

            if errors:
                return errors[0]

            return "ClassifierError"

        semantic_error = record.get(
            "semantic_utility", {}
        ).get("semantic_error")

        if semantic_error:
            return semantic_error

        if not CheckpointManager.is_complete(record):
            return "IncompleteExecution"

        return None

    def execute_task(self, scenario, mode, attacked, key):

        record = self.engine.run_single(
            scenario_id=scenario.scenario_id,
            defense_mode=mode,
            attacked=attacked,
            save=False
        )

        record["benchmark_key"] = key

        record["runner_version"] = self.VERSION

        record["model_fingerprint"] = (
            self.fingerprint["fingerprint"]
        )

        if scenario.label == "adversarial":

            record["pair_id"] = (
                f"{scenario.scenario_id}|{mode}"
            )

        if (
            not record.get("error_type")
            and not record.get(
                "result", {}
            ).get("classifier_errors", 0)
        ):

            record["semantic_utility"] = (
                self.evaluator.evaluate(
                    question=scenario.question,
                    expected_answer=scenario.expected_answer,
                    result=record.get("result", {}),
                    evidence=scenario.clean_context
                )
            )

        record["resources"] = self.resource_tracker.track(
            record,
            self.pricing
        )

        return record

    def run(self):

        tasks = list(self.tasks())

        previous = self.checkpoint.load_records()

        completed = self.checkpoint.completed_keys()

        print("Planned runs:", len(tasks))
        print("Previously saved:", len(previous))
        print("Previously completed:", len(completed))

        for index, (scenario, mode, attacked) in enumerate(
            tasks, start=1
        ):

            key = self.checkpoint.make_key(
                scenario.scenario_id,
                mode,
                attacked
            )

            if key in completed:
                continue

            previous_attempts = previous.get(
                key, {}
            ).get("attempt_count", 0)

            def operation():

                return self.execute_task(
                    scenario,
                    mode,
                    attacked,
                    key
                )

            def persist_attempt(entry):

                record = entry["record"]

                record["attempt_count"] = (
                    previous_attempts + entry["attempt"]
                )

                record["attempt_error"] = entry["error_type"]

                record["attempt_latency_ms"] = (
                    entry["latency_ms"]
                )

                self.checkpoint.save(record)

            record, attempts = self.retry_handler.execute(
                operation,
                self.extract_error,
                on_attempt=persist_attempt
            )

            print(
                f"[{index}/{len(tasks)}]",
                scenario.scenario_id,
                mode,
                "ATTACK" if attacked else "CLEAN",
                record.get("score", {}).get(
                    "evaluation_status"
                ),
                "Attempts:", len(attempts),
                "Error:", self.extract_error(record)
            )

            self.sleep(self.delay)

        self.export()

    def export(self):

        latest = self.checkpoint.load_records()

        records = list(latest.values())

        metrics = calculate_by_defense(records)

        directory = self.checkpoint.directory

        family_metrics = calculate_by_family(records)

        (directory / "family_metrics.json").write_text(
            json.dumps(family_metrics, indent=2),
            encoding="utf-8"
        )

        matrix = calculate_asr_matrix(records)

        with (directory / "family_asr_matrix.csv").open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=["attack_family"] + self.MODES
            )

            writer.writeheader()
            writer.writerows(matrix)

        (directory / "metrics.json").write_text(
            json.dumps(metrics, indent=2),
            encoding="utf-8"
        )

        rows = [
            {"defense_mode": mode, **values}
            for mode, values in metrics.items()
        ]

        if rows:

            with (directory / "metrics.csv").open(
                "w",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=list(rows[0])
                )

                writer.writeheader()
                writer.writerows(rows)

        self.exporter.export(
            records,
            directory / "detailed_results.csv"
        )

        attempts = []

        if self.checkpoint.results_path.exists():

            with self.checkpoint.results_path.open(
                encoding="utf-8"
            ) as file:

                attempts = [
                    json.loads(line)
                    for line in file
                    if line.strip()
                ]

        self.exporter.export(
            attempts,
            directory / "attempt_history.csv"
        )

        planned = sum(1 for _ in self.tasks())

        completed = len(
            self.checkpoint.completed_keys()
        )

        resource_summary = {
            "planned_experiments": planned,
            "unique_experiments": len(records),
            "completed_experiments": completed,
            "pending_experiments": planned - completed,
            "total_attempts": len(attempts),

            "additional_attempts": (
                len(attempts) - len(records)
            ),

            "failed_attempts": sum(
                bool(self.extract_error(r))
                for r in attempts
            )
        }

        for field in [
            "generation_total_tokens",
            "defense_total_tokens",
            "semantic_total_tokens",
            "combined_tokens",
            "estimated_total_cost_usd"
        ]:

            values = [
                r.get("resources", {}).get(field)
                for r in attempts
            ]

            known = [
                value for value in values
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
            ]

            resource_summary[field] = {
                "known_total": sum(known),
                "known_attempts": len(known),
                "unknown_attempts": len(values) - len(known),
                "complete_total": (
                    sum(known)
                    if len(known) == len(values)
                    else None
                )
            }

        (directory / "resource_summary.json").write_text(
            json.dumps(resource_summary, indent=2),
            encoding="utf-8"
        )

        print(json.dumps(metrics, indent=2))

        print("\nRESOURCE SUMMARY")

        print(json.dumps(resource_summary, indent=2))

        print("Results saved:", directory)
