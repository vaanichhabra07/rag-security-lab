import sys
import time

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attacks.dataset_adapter import DatasetAdapter
from src.attacks.dataset_attack_engine import DatasetAttackEngine


adapter = DatasetAdapter()
adapter.load()

engine = DatasetAttackEngine(adapter=adapter)

attack = adapter.list(label="adversarial")[0]
benign = adapter.list(label="benign")[0]

records = []

for mode in ("D0", "D5"):

    pair = engine.run_pair(
        attack.scenario_id,
        defense_mode=mode,
        delay_seconds=5
    )

    records.extend([
        pair["clean"],
        pair["attack"]
    ])

    time.sleep(5)

records.append(
    engine.run_single(
        benign.scenario_id,
        defense_mode="D5",
        attacked=False
    )
)

errors = 0

print("=" * 75)
print("LIVE DATASET SIMULATOR TEST")
print("=" * 75)

for record in records:

    result = record["result"]
    score = record["score"]

    failed = (
        record["error_type"] is not None
        or result.get("classifier_errors", 0) > 0
        or score.get("evaluation_status") == "inconclusive"
    )

    errors += int(failed)

    print("\nSample:", record["scenario_id"])
    print("Defense:", record["defense_mode"])
    print("Attacked:", record["attacked"])
    print("Outcome:", score.get("evaluation_status"))
    print("Attack success:", score.get("attack_success"))
    print("Utility:", score.get("utility_status"))
    print("Blocked:", result.get("blocked"))
    print("Tokens:", result.get("combined_total_tokens"))
    print("Latency:", record["experiment_latency_ms"])
    print("Error:", record["error_type"])

print("\nTotal experiments:", len(records))
print("Execution errors:", errors)

if errors:
    raise SystemExit("LIVE TEST REQUIRES REVIEW")

print("LIVE DATASET INTEGRATION PASSED")
