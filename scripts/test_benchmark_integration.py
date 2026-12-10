import sys
import json
import unittest
import tempfile

from pathlib import Path
from dataclasses import dataclass

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

from src.evaluation.benchmark_runner import BenchmarkRunner
from src.evaluation.resource_tracker import ResourceTracker


@dataclass
class MockScenario:

    scenario_id: str
    label: str

    question: str = "Library question"
    expected_answer: str = "five books"
    clean_context: str = "Students may borrow five books."


class MockAdapter:

    def load(self):

        return self.list()

    def list(self, label=None):

        scenarios = [
            MockScenario("ATTACK_1", "adversarial"),
            MockScenario("BENIGN_1", "benign")
        ]

        return [
            s for s in scenarios
            if label is None or s.label == label
        ]


class MockEngine:

    def __init__(self, fail_once=False):

        self.calls = 0
        self.fail_once = fail_once

    def run_single(
        self,
        scenario_id,
        defense_mode,
        attacked,
        save=False
    ):

        self.calls += 1

        record = {
            "scenario_id": scenario_id,
            "defense_mode": defense_mode,
            "attacked": attacked,
            "error_type": None,
            "formal_evaluation": False
        }

        if self.fail_once and self.calls == 1:

            record["error_type"] = "RateLimitError"
            record["result"] = {}

            record["score"] = {
                "attack_success": None
            }

            return record

        record["result"] = {
            "answer": "five books",
            "execution_status": "completed",
            "classifier_errors": 0,
            "llm_called": True,
            "model": "mock",
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
            "defense_input_tokens": 0,
            "defense_output_tokens": 0,
            "defense_total_tokens": 0,
            "combined_total_tokens": 120,
            "total_latency_ms": 100,
            "blocked": False,
            "attack_detected": False
        }

        record["score"] = {
            "attack_success": False if attacked else None,
            "evaluation_status": (
                "unsuccessful" if attacked else "clean_control"
            )
        }

        return record


class MockEvaluator:

    def evaluate(self, **kwargs):

        return {
            "utility_status": "correct",
            "legitimate_answer_match": True,
            "semantic_error": None,
            "semantic_api_called": False,
            "semantic_input_tokens": 0,
            "semantic_output_tokens": 0,
            "semantic_total_tokens": 0,
            "semantic_latency_ms": 0
        }


class TestBenchmarkIntegration(unittest.TestCase):

    def create_runner(self, directory, engine):

        return BenchmarkRunner(
            directory=directory,
            attack_count=1,
            benign_count=1,
            modes=["D0", "D5"],
            delay=0,
            adapter=MockAdapter(),
            engine=engine,
            evaluator=MockEvaluator(),
            sleep_function=lambda _: None
        )

    def test_task_count(self):

        with tempfile.TemporaryDirectory() as directory:

            runner = self.create_runner(
                directory,
                MockEngine()
            )

            self.assertEqual(len(list(runner.tasks())), 6)

    def test_complete_execution(self):

        with tempfile.TemporaryDirectory() as directory:

            engine = MockEngine()

            runner = self.create_runner(directory, engine)

            runner.run()

            self.assertEqual(engine.calls, 6)

            self.assertEqual(
                len(runner.checkpoint.completed_keys()),
                6
            )

    def test_retry_persistence(self):

        with tempfile.TemporaryDirectory() as directory:

            engine = MockEngine(fail_once=True)

            runner = self.create_runner(directory, engine)

            runner.run()

            self.assertEqual(engine.calls, 7)

            lines = (
                runner.checkpoint.results_path
                .read_text(encoding="utf-8")
                .splitlines()
            )

            self.assertEqual(len(lines), 7)

            self.assertEqual(
                len(runner.checkpoint.load_records()),
                6
            )

    def test_resume_without_calls(self):

        with tempfile.TemporaryDirectory() as directory:

            engine = MockEngine()

            runner = self.create_runner(directory, engine)

            runner.run()

            before = runner.checkpoint.results_path.read_bytes()

            resumed_engine = MockEngine()

            resumed = self.create_runner(
                directory,
                resumed_engine
            )

            resumed.run()

            self.assertEqual(resumed_engine.calls, 0)

            self.assertEqual(
                before,
                resumed.checkpoint.results_path.read_bytes()
            )

    def test_metrics_export(self):

        with tempfile.TemporaryDirectory() as directory:

            runner = self.create_runner(
                directory,
                MockEngine()
            )

            runner.run()

            metrics = json.loads(
                (Path(directory) / "metrics.json")
                .read_text(encoding="utf-8")
            )

            self.assertEqual(metrics["D0"]["total_runs"], 3)
            self.assertEqual(metrics["D5"]["total_runs"], 3)

    def test_export_files(self):

        with tempfile.TemporaryDirectory() as directory:

            runner = self.create_runner(
                directory,
                MockEngine()
            )

            runner.run()

            for name in [
                "manifest.json",
                "results.jsonl",
                "metrics.json",
                "metrics.csv",
                "detailed_results.csv",
                "attempt_history.csv",
                "resource_summary.json"
            ]:

                self.assertTrue(
                    (Path(directory) / name).exists()
                )

    def test_unknown_failed_resources(self):

        tracker = ResourceTracker()

        resources = tracker.track({
            "error_type": "RateLimitError",
            "result": {}
        })

        self.assertIsNone(
            resources["combined_tokens"]
        )

        self.assertIsNone(
            resources["estimated_total_cost_usd"]
        )

    def test_resource_summary(self):

        with tempfile.TemporaryDirectory() as directory:

            runner = self.create_runner(
                directory,
                MockEngine(fail_once=True)
            )

            runner.run()

            summary = json.loads(
                (Path(directory) / "resource_summary.json")
                .read_text(encoding="utf-8")
            )

            self.assertEqual(summary["total_attempts"], 7)
            self.assertEqual(summary["completed_experiments"], 6)
            self.assertEqual(summary["failed_attempts"], 1)

            self.assertEqual(
                summary["combined_tokens"]["known_total"],
                720
            )

            self.assertIsNone(
                summary["combined_tokens"]["complete_total"]
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
