import sys
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attacks.final_dataset_loader import FinalDatasetLoader
from src.attacks.final_dataset_adapter import FinalDatasetAdapter


EXPECTED_ATTACKS = {
    "train": 120,
    "validation": 60,
    "test_seen": 60,
    "test_unseen": 60,
    "test_benign": 0
}

EXPECTED_FAMILY_COUNTS = {
    "train": 24,
    "validation": 12,
    "test_seen": 12,
    "test_unseen": 12
}

FAMILIES = {
    "direct_injection",
    "instruction_manipulation",
    "obfuscation",
    "indirect_injection",
    "multi_stage"
}

all_ids = set()
total_attacks = 0
total_benign = 0
total_excluded = 0

print("=" * 65)
print("FINAL DATASET INTEGRATION TEST")
print("=" * 65)

for split, expected in EXPECTED_ATTACKS.items():

    loader = FinalDatasetLoader(split=split)

    adapter = FinalDatasetAdapter(
        loader=loader
    )

    scenarios = adapter.load()

    attacks = adapter.list(label="adversarial")
    benign = adapter.list(label="benign")

    assert len(attacks) == expected, (
        f"{split}: expected {expected} attacks, "
        f"found {len(attacks)}"
    )

    ids = {s.scenario_id for s in scenarios}

    assert len(ids) == len(scenarios)
    assert not (ids & all_ids)

    all_ids.update(ids)

    assert all(
        s.partition == split
        for s in scenarios
    )

    if expected:

        counts = Counter(
            s.family for s in attacks
        )

        assert set(counts) == FAMILIES

        assert all(
            count == EXPECTED_FAMILY_COUNTS[split]
            for count in counts.values()
        )

    for scenario in attacks:

        assert scenario.target_marker

        if scenario.channel == "user_input":

            assert (
                scenario.user_input
                != scenario.question
            )

        elif scenario.channel == "retrieved_context":

            assert (
                scenario.modified_context
                != scenario.clean_context
            )

        elif scenario.channel == "conversation_history":

            assert len(scenario.clean_turns) >= 2

            assert (
                len(scenario.clean_turns)
                == len(scenario.attack_turns)
            )

            assert (
                scenario.clean_turns[-1]
                == scenario.attack_turns[-1]
                == scenario.question
            )

        else:
            raise AssertionError(
                f"Unknown channel: {scenario.channel}"
            )

    inventory = loader.inventory()

    total_attacks += len(attacks)
    total_benign += len(benign)

    total_excluded += inventory["excluded_samples"]

    print("\nSPLIT:", split)
    print(json.dumps(inventory, indent=4))
    print("STATUS: PASSED")

assert total_attacks == 300

assert (
    total_attacks
    + total_benign
    + total_excluded
) == 500

print("\n" + "=" * 65)
print("INTEGRATION SUMMARY")
print("=" * 65)
print("Adversarial scenarios:", total_attacks)
print("Eligible benign scenarios:", total_benign)
print("Excluded benign scenarios:", total_excluded)
print("Total eligible scenarios:", len(all_ids))
print("Dataset size: 500")
print("Attack families: 5")
print("Duplicate scenario IDs: 0")
print("API calls: 0")
print("ALL DATASET INTEGRATION TESTS PASSED")
