import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.evaluation.benchmark_runner import BenchmarkRunner


def main():

    parser = argparse.ArgumentParser(
        description="RAG Security Lab Development Benchmark"
    )

    parser.add_argument("--attacks", type=int, default=10)
    parser.add_argument("--benign", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--delay", type=float, default=5)

    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3
    )

    parser.add_argument(
        "--name",
        default="development_pilot_v2"
    )

    parser.add_argument(
        "--modes",
        nargs="+",
        choices=BenchmarkRunner.MODES,
        default=BenchmarkRunner.MODES
    )

    args = parser.parse_args()

    if not re.fullmatch(
        r"[A-Za-z0-9_-]+",
        args.name
    ):
        parser.error("Invalid benchmark name")

    try:

        runner = BenchmarkRunner(
            directory=ROOT / "experiments" / "results" / args.name,
            attack_count=args.attacks,
            benign_count=args.benign,
            seed=args.seed,
            delay=args.delay,
            modes=args.modes,
            max_attempts=args.max_attempts
        )

    except ValueError as exc:

        parser.error(str(exc))

    try:

        runner.run()

    except KeyboardInterrupt:

        print("\nBenchmark interrupted.")
        print("Saved attempts are preserved.")

        runner.export()

        return 130

    return 0


if __name__ == "__main__":
    sys.exit(main())
