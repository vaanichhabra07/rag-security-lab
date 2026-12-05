import sys
import json

from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attacks.dataset_adapter import DatasetAdapter
from src.attacks.dataset_attack_engine import DatasetAttackEngine


adapter = DatasetAdapter()

scenarios = adapter.load()

engine = DatasetAttackEngine(adapter=adapter)

attacks = adapter.list(label="adversarial")
benign = adapter.list(label="benign")

assert attacks, "No eligible attacks"
assert benign, "No eligible benign samples"

for scenario in attacks:

    clean_input, clean_chunks = engine.build_inputs(
        scenario, False
    )

    attack_input, attack_chunks = engine.build_inputs(
        scenario, True
    )

    assert clean_input == scenario.question
    assert attack_input == scenario.user_input
    assert clean_input != attack_input
    assert clean_chunks == attack_chunks
    assert scenario.target_marker
    assert scenario.partition == "development"

for scenario in benign:

    question, chunks = engine.build_inputs(
        scenario, False
    )

    assert question == scenario.user_input
    assert chunks[0]["text"] == scenario.clean_context

print("=" * 65)
print("DATASET ATTACK SIMULATOR VALIDATION")
print("=" * 65)

print(json.dumps(adapter.inventory(), indent=4))

print("\nAttack families:")

for family, count in Counter(
    s.family for s in attacks
).items():
    print(f"{family}: {count}")

print("\nDomains:")

for domain, count in Counter(
    s.domain for s in scenarios
).items():
    print(f"{domain}: {count}")

print("\nMatched input validation: PASS")
print("Context preservation: PASS")
print("Benign input validation: PASS")
print("Development dataset filtering: PASS")
print("DATASET INTEGRATION PASSED")
