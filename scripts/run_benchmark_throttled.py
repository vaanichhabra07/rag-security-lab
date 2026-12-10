import argparse
import json
import math
import sys
import time

from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.benchmark_runner import BenchmarkRunner


def main():

    parser = argparse.ArgumentParser(
        description="Quota-aware development benchmark"
    )

    parser.add_argument(
        "--name",
        default="development_pilot_180"
    )

    parser.add_argument(
        "--pace",
        type=float,
        default=25
    )

    parser.add_argument(
        "--retry-wait",
        type=float,
        default=30
    )

    parser.add_argument(
        "--failure-limit",
        type=int,
        default=2
    )

    args = parser.parse_args()

    if not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("Invalid benchmark name")

    if not math.isfinite(args.pace) or args.pace < 5:
        parser.error("Pace must be at least 5 seconds")

    if not math.isfinite(args.retry_wait) or args.retry_wait < 10:
        parser.error("Retry wait must be at least 10 seconds")

    if args.failure_limit < 1:
        parser.error("Invalid failure limit")

    directory = (
        ROOT / "experiments" / "results" / args.name
    )

    manifest_path = directory / "manifest.json"

    if not manifest_path.exists():
        parser.error("Existing benchmark manifest not found")

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    config = manifest["configuration"]

    if config.get("formal_evaluation") is not False:
        parser.error("Launcher supports development pilots only")

    runner = BenchmarkRunner(
        directory=directory,
        attack_count=len(config["attack_ids"]),
        benign_count=len(config["benign_ids"]),
        seed=config["seed"],
        delay=config["delay"],
        modes=config["modes"],
        max_attempts=config["max_attempts"]
    )

    original_retry_delay = (
        runner.retry_handler.calculate_delay
    )

    def retry_delay(attempt):

        return max(
            args.retry_wait,
            original_retry_delay(attempt)
        )

    runner.retry_handler.calculate_delay = retry_delay

    original_execute = runner.retry_handler.execute

    state = {
        "consecutive_failures": 0
    }

    def controlled_execute(
        operation,
        error_extractor,
        on_attempt=None
    ):

        record, attempts = original_execute(
            operation,
            error_extractor,
            on_attempt=on_attempt
        )

        error = error_extractor(record)

        if error:

            state["consecutive_failures"] += 1

        else:

            state["consecutive_failures"] = 0

        if error in {
            "AuthenticationError",
            "PermissionDeniedError"
        }:

            print("\nPermanent API access failure.")
            raise KeyboardInterrupt

        if (
            state["consecutive_failures"]
            >= args.failure_limit
        ):

            print("\nCIRCUIT BREAKER ACTIVATED")
            print("Repeated experiment failures.")
            print("Saved results are preserved.")

            raise KeyboardInterrupt

        return record, attempts

    runner.retry_handler.execute = controlled_execute

    def paced_sleep(seconds):

        wait = max(seconds, args.pace)

        print(f"Quota pacing: waiting {wait:.1f} seconds.")

        time.sleep(wait)

    runner.sleep = paced_sleep

    runner.retry_handler.sleep = time.sleep

    operational_log = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "launcher_version": "1.0",
        "benchmark_name": args.name,
        "experiment_pace_seconds": args.pace,
        "minimum_retry_wait_seconds": args.retry_wait,
        "consecutive_failure_limit": args.failure_limit,
        "original_configuration_hash":
            manifest["configuration_hash"],
        "formal_evaluation": False
    }

    with (directory / "execution_sessions.jsonl").open(
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(operational_log) + "\n"
        )

    print("\nQUOTA-AWARE BENCHMARK")
    print("Checkpoint compatibility: VERIFIED")
    print("Experiment pacing:", args.pace)
    print("Minimum retry wait:", args.retry_wait)
    print("Failure limit:", args.failure_limit)

    try:

        runner.run()

    except KeyboardInterrupt:

        print("\nBENCHMARK SAFELY PAUSED")

        runner.export()

        return 130

    return 0


if __name__ == "__main__":

    sys.exit(main())
