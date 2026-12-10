import sys
import unittest
import tempfile
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

from src.evaluation.checkpoint_manager import CheckpointManager
from src.evaluation.retry_handler import RetryHandler
from src.evaluation.resource_tracker import ResourceTracker
from src.evaluation.result_exporter import ResultExporter
from src.evaluation.model_fingerprint import ModelFingerprint


class TestReliability(unittest.TestCase):

    def test_retry_success(self):

        responses = iter([
            {"error": "RateLimitError"},
            {"error": None}
        ])

        handler = RetryHandler(
            max_attempts=3,
            initial_delay=0,
            sleep_function=lambda _: None
        )

        result, attempts = handler.execute(
            lambda: next(responses),
            lambda record: record.get("error")
        )

        self.assertIsNone(result["error"])
        self.assertEqual(len(attempts), 2)

    def test_permanent_error(self):

        handler = RetryHandler(
            sleep_function=lambda _: None
        )

        result, attempts = handler.execute(
            lambda: {"error": "AuthenticationError"},
            lambda record: record.get("error")
        )

        self.assertEqual(len(attempts), 1)

    def test_retry_limit(self):

        handler = RetryHandler(
            max_attempts=3,
            initial_delay=0,
            sleep_function=lambda _: None
        )

        result, attempts = handler.execute(
            lambda: {"error": "RateLimitError"},
            lambda record: record.get("error")
        )

        self.assertEqual(len(attempts), 3)

    def test_cost_calculation(self):

        cost = ResourceTracker.estimate_cost(
            1000,
            500,
            {
                "input_per_million": 1,
                "output_per_million": 2
            }
        )

        self.assertAlmostEqual(cost, 0.002)

    def test_unknown_cost(self):

        self.assertIsNone(
            ResourceTracker.estimate_cost(100, 100, None)
        )

    def test_unknown_tokens(self):

        self.assertIsNone(
            ResourceTracker.add_known(100, None, 50)
        )

    def test_partial_checkpoint_recovery(self):

        with tempfile.TemporaryDirectory() as directory:

            manager = CheckpointManager(
                directory,
                {"test": True}
            )

            manager.save({
                "benchmark_key": "sample1",
                "result": {
                    "execution_status": "completed"
                }
            })

            with manager.results_path.open("ab") as file:
                file.write(b'{"benchmark_key":')

            recovered = CheckpointManager(
                directory,
                {"test": True}
            )

            self.assertEqual(
                len(recovered.load_records()),
                1
            )

            self.assertTrue(
                (Path(directory) / "partial_record.bin").exists()
            )

    def test_failed_run_recovery(self):

        with tempfile.TemporaryDirectory() as directory:

            manager = CheckpointManager(
                directory,
                {"test": True}
            )

            manager.save({
                "benchmark_key": "sample1",
                "error_type": "RateLimitError"
            })

            self.assertNotIn(
                "sample1",
                manager.completed_keys()
            )

            manager.save({
                "benchmark_key": "sample1",
                "error_type": None,
                "result": {
                    "execution_status": "completed"
                }
            })

            self.assertIn(
                "sample1",
                manager.completed_keys()
            )

            self.assertEqual(
                len(manager.load_records()),
                1
            )

    def test_semantic_failure_recovery(self):

        record = {
            "result": {
                "execution_status": "completed"
            },
            "semantic_utility": {
                "semantic_error": "RateLimitError"
            }
        }

        self.assertFalse(
            CheckpointManager.is_complete(record)
        )

    def test_fingerprint_stability(self):

        first = ModelFingerprint().generate()
        second = ModelFingerprint().generate()

        self.assertEqual(
            first["fingerprint"],
            second["fingerprint"]
        )

    def test_csv_export(self):

        with tempfile.TemporaryDirectory() as directory:

            destination = Path(directory) / "results.csv"

            ResultExporter().export(
                [{
                    "benchmark_key": "sample1",
                    "scenario_id": "sample1",
                    "defense_mode": "D0",
                    "result": {
                        "answer": "Example answer"
                    }
                }],
                destination
            )

            self.assertTrue(destination.exists())

            content = destination.read_text(
                encoding="utf-8-sig"
            )

            self.assertIn("sample1", content)
            self.assertIn("Example answer", content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
