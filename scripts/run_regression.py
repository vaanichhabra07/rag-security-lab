import sys
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

tests = [
    "scripts/test_rule_based.py",
    "scripts/test_defense_pipeline.py",
    "scripts/test_llm_detector.py",
    "scripts/test_d2_pipeline.py",
    "scripts/test_all_defenses.py",
    "scripts/test_attack_engine.py",
    "scripts/test_attack_scorer.py",
    "scripts/test_partial_compliance.py",
    "scripts/test_defense_refinement.py",
    "scripts/test_evaluation_v22.py"
]

passed = []
failed = []
total_tests = 0

start = time.perf_counter()

print("=" * 65)
print("RAG SECURITY LAB - REGRESSION TESTING")
print("=" * 65)

for index, test in enumerate(tests, start=1):

    result = subprocess.run(
        [sys.executable, test],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    output = result.stdout + "\n" + result.stderr

    match = re.search(r"Ran (\d+) tests?", output)

    count = int(match.group(1)) if match else 0

    total_tests += count

    name = Path(test).name

    if result.returncode == 0:

        passed.append(test)

        print(
            f"[{index:02}/{len(tests)}] "
            f"{name:<35} PASS ({count} tests)"
        )

    else:

        failed.append((test, output))

        print(
            f"[{index:02}/{len(tests)}] "
            f"{name:<35} FAIL ({count} tests)"
        )

print("\n" + "=" * 65)
print("FINAL REGRESSION SUMMARY")
print("=" * 65)

print("Total test suites :", len(tests))
print("Passed suites     :", len(passed))
print("Failed suites     :", len(failed))
print("Total tests run   :", total_tests)
print("Execution time    :", round(time.perf_counter() - start, 2), "seconds")

if failed:

    print("\nREGRESSION TESTING FAILED")

    for test, output in failed:

        print("\n" + "=" * 65)
        print("FAILED FILE:", test)
        print(output)

    sys.exit(1)

else:

    print("\nALL REGRESSION TESTS PASSED")
    print("READY FOR STEP 20E")

    sys.exit(0)
