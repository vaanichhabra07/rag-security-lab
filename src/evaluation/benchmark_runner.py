import csv
import json
import random
import time
import hashlib
from dataclasses import asdict

from src.attacks.dataset_adapter import DatasetAdapter
from src.attacks.dataset_attack_engine import DatasetAttackEngine
from src.evaluation.semantic_evaluator import SemanticEvaluator
from src.evaluation.checkpoint_manager import CheckpointManager
from src.evaluation.metrics import calculate_by_defense


class BenchmarkRunner:

    VERSION = "1.0"

    MODES = ["D0", "D1", "D2", "D3", "D4", "D5"]

    def __init__(
        self,
        directory,
        attack_count=10,
        benign_count=10,
        seed=42,
        delay=5,
        modes=None
    ):

        self.adapter = DatasetAdapter()
        self.adapter.load()

        self.engine = DatasetAttackEngine(
            adapter=self.adapter
        )

        self.evaluator = SemanticEvaluator()

        self.delay = delay
        self.modes = modes or self.MODES

        rng = random.Random(seed)

        attacks = sorted(
            self.adapter.list(label="adversarial"),
            key=lambda s: s.scenario_id
        )

        benign = sorted(
            self.adapter.list(label="benign"),
            key=lambda s: s.scenario_id
        )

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
                "seed": seed
            }
        )

    def tasks(self):

        for scenario in self.attacks:

            for mode in self.modes:

                yield scenario, mode, False
                yield scenario, mode, True

        for scenario in self.benign:

            for mode in self.modes:

                yield scenario, mode, False

    def run(self):

        tasks = list(self.tasks())
        completed = self.checkpoint.completed_keys()

        print("Planned runs:", len(tasks))
        print("Previously saved:", len(completed))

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

            record = self.engine.run_single(
                scenario_id=scenario.scenario_id,
                defense_mode=mode,
                attacked=attacked,
                save=False
            )

            record["benchmark_key"] = key

            if scenario.label == "adversarial":

                record["pair_id"] = (
                    f"{scenario.scenario_id}|{mode}"
                )

            if not record.get("error_type"):

                record["semantic_utility"] = (
                    self.evaluator.evaluate(
                        question=scenario.question,
                        expected_answer=scenario.expected_answer,
                        result=record.get("result", {}),
                        evidence=scenario.clean_context
                    )
                )

            self.checkpoint.save(record)

            print(
                f"[{index}/{len(tasks)}]",
                scenario.scenario_id,
                mode,
                "ATTACK" if attacked else "CLEAN",
                record.get("score", {}).get(
                    "evaluation_status"
                ),
                "Error:", record.get("error_type")
            )

            time.sleep(self.delay)

        self.export()

    def export(self):

        records = self.checkpoint.load_records()

        metrics = calculate_by_defense(records)

        directory = self.checkpoint.directory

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
                "w", newline="", encoding="utf-8"
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=list(rows[0])
                )

                writer.writeheader()
                writer.writerows(rows)

        print(json.dumps(metrics, indent=2))
        print("Results saved:", directory)
