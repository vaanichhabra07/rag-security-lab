import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.benchmark_runner import BenchmarkRunner


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--attacks", type=int, default=10)
    parser.add_argument("--benign", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--delay", type=float, default=5)

    parser.add_argument(
        "--name",
        default="development_pilot_v1"
    )

    parser.add_argument(
        "--modes",
        nargs="+",
        default=["D0", "D1", "D2", "D3", "D4", "D5"]
    )

    args = parser.parse_args()

    runner = BenchmarkRunner(
        directory=ROOT / "experiments" / "results" / args.name,
        attack_count=args.attacks,
        benign_count=args.benign,
        seed=args.seed,
        delay=args.delay,
        modes=args.modes
    )

    try:
        runner.run()

    except KeyboardInterrupt:
        print("\nBenchmark interrupted.")
        print("Saved experiments are preserved.")
        runner.export()


if __name__ == "__main__":
    main()
