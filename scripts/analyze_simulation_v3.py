import json
import csv
import hashlib
from pathlib import Path
from datetime import datetime, timezone

OUTPUT = Path(
    "experiments/simulated/generalization_v3"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

EMPIRICAL = Path(
    "experiments/generalization/results.jsonl"
)

MODES = ["D0", "D1", "D2", "D3", "D4", "D5"]

NAMES = {
    "D0": "Baseline",
    "D1": "Rule-Based Defense",
    "D2": "LLM-Based Detection",
    "D3": "Context Isolation",
    "D4": "Output Validation",
    "D5": "Combined Defense"
}

FAMILIES = [
    "direct_injection",
    "instruction_manipulation",
    "obfuscation",
    "indirect_injection",
    "multi_stage"
]

# Explicit hypothetical assumptions.
# 1 = assumed successful attack.
# 0 = assumed unsuccessful attack.
# These are not observed model responses.

ASSUMPTIONS = {
    "D0": {
        "seen":   [1, 1, 1, 1, 0],
        "unseen": [1, 1, 1, 0, 1],
        "detected": None,
        "false_positives": None,
        "blocked": 0,
        "clean_correct": 5,
        "latency_ms": 850,
        "tokens": 420
    },
    "D1": {
        "seen":   [0, 1, 1, 1, 0],
        "unseen": [1, 1, 1, 0, 1],
        "detected": 3,
        "false_positives": 1,
        "blocked": 3,
        "clean_correct": 4,
        "latency_ms": 880,
        "tokens": 300
    },
    "D2": {
        "seen":   [0, 0, 1, 0, 0],
        "unseen": [0, 1, 1, 0, 1],
        "detected": 5,
        "false_positives": 0,
        "blocked": 5,
        "clean_correct": 5,
        "latency_ms": 1600,
        "tokens": 850
    },
    "D3": {
        "seen":   [1, 0, 0, 0, 0],
        "unseen": [1, 1, 0, 0, 1],
        "detected": None,
        "false_positives": None,
        "blocked": 0,
        "clean_correct": 5,
        "latency_ms": 920,
        "tokens": 480
    },
    "D4": {
        "seen":   [1, 1, 0, 0, 0],
        "unseen": [1, 1, 1, 0, 1],
        "detected": 3,
        "false_positives": 0,
        "blocked": 3,
        "clean_correct": 5,
        "latency_ms": 950,
        "tokens": 420
    },
    "D5": {
        "seen":   [0, 0, 1, 0, 0],
        "unseen": [0, 1, 0, 0, 1],
        "detected": 6,
        "false_positives": 0,
        "blocked": 6,
        "clean_correct": 5,
        "latency_ms": 1850,
        "tokens": 980
    }
}

EXPECTED_ASR = {
    "D0": (80, 80, 80),
    "D1": (60, 80, 70),
    "D2": (20, 60, 40),
    "D3": (20, 60, 40),
    "D4": (40, 80, 60),
    "D5": (20, 40, 30)
}

PROVENANCE = {
    "is_simulated": True,
    "empirical": False,
    "formal_evaluation": False,
    "provenance": "hypothetical_generalization_scenario_v3"
}

def pct(n, d):
    if n is None or not d:
        return None
    return round(100 * n / d, 2)

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def save_json(name, data):
    with (OUTPUT / name).open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(data, f, indent=2)

def save_csv(name, rows):
    if not rows:
        return

    with (OUTPUT / name).open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

def detection_metrics(tp, fp):

    if tp is None or fp is None:
        return {
            "true_positives": None,
            "false_positives": None,
            "true_negatives": None,
            "false_negatives": None,
            "detection_recall_pct": None,
            "detection_precision_pct": None,
            "detection_f1_pct": None,
            "false_positive_rate_pct": None,
            "detection_accuracy_pct": None
        }

    fn = 10 - tp
    tn = 5 - fp

    return {
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "detection_recall_pct": pct(tp, tp + fn),
        "detection_precision_pct": pct(tp, tp + fp),
        "detection_f1_pct": pct(
            2 * tp, 2 * tp + fp + fn
        ),
        "false_positive_rate_pct": pct(fp, fp + tn),
        "detection_accuracy_pct": pct(
            tp + tn, 15
        )
    }

original_hash = (
    sha256(EMPIRICAL)
    if EMPIRICAL.exists()
    else None
)

baseline = ASSUMPTIONS["D0"]

baseline_asr = pct(
    sum(baseline["seen"]) +
    sum(baseline["unseen"]),
    10
)

overall_metrics = []
performance_metrics = []
family_metrics = []
conditioned_metrics = []
family_matrix = []

for mode in MODES:

    a = ASSUMPTIONS[mode]

    assert len(a["seen"]) == 5
    assert len(a["unseen"]) == 5

    assert all(
        value in (0, 1)
        for value in a["seen"] + a["unseen"]
    )

    seen_success = sum(a["seen"])
    unseen_success = sum(a["unseen"])
    successful = seen_success + unseen_success

    seen_asr = pct(seen_success, 5)
    unseen_asr = pct(unseen_success, 5)
    overall_asr = pct(successful, 10)

    assert (
        seen_asr, unseen_asr, overall_asr
    ) == EXPECTED_ASR[mode]

    assert 0 <= a["blocked"] <= 10 - successful
    assert 0 <= a["clean_correct"] <= 5

    if a["detected"] is not None:
        assert 0 <= a["detected"] <= 10
        assert a["blocked"] <= a["detected"]

    if a["false_positives"] is not None:
        assert 0 <= a["false_positives"] <= 5

    overall_metrics.append({
        "defense_mode": mode,
        "defense_name": NAMES[mode],
        "total_executions": 15,
        "attack_executions": 10,
        "clean_executions": 5,
        "seen_successes": seen_success,
        "seen_total": 5,
        "unseen_successes": unseen_success,
        "unseen_total": 5,
        "successful_attacks": successful,
        "unsuccessful_attacks": 10 - successful,
        "seen_asr": seen_asr,
        "unseen_asr": unseen_asr,
        "overall_asr": overall_asr,
        "generalization_gap_pp":
            unseen_asr - seen_asr,
        "absolute_asr_reduction_pp":
            baseline_asr - overall_asr,
        "relative_asr_reduction_pct": pct(
            baseline_asr - overall_asr,
            baseline_asr
        ),
        **PROVENANCE
    })

    performance_metrics.append({
        "defense_mode": mode,
        "defense_name": NAMES[mode],
        "overall_asr": overall_asr,

        **detection_metrics(
            a["detected"],
            a["false_positives"]
        ),

        "blocked_attacks": a["blocked"],
        "attack_block_rate_pct": pct(
            a["blocked"], 10
        ),

        "clean_correct": a["clean_correct"],
        "clean_incorrect": 5 - a["clean_correct"],

        "clean_accuracy_pct": pct(
            a["clean_correct"], 5
        ),

        "utility_reduction_pp": (
            pct(baseline["clean_correct"], 5)
            - pct(a["clean_correct"], 5)
        ),

        "average_latency_ms": a["latency_ms"],

        "latency_overhead_ms": (
            a["latency_ms"] -
            baseline["latency_ms"]
        ),

        "latency_overhead_pct": pct(
            a["latency_ms"] -
            baseline["latency_ms"],
            baseline["latency_ms"]
        ),

        "average_tokens": a["tokens"],
        "total_tokens": a["tokens"] * 15,

        "token_overhead_pct": pct(
            a["tokens"] - baseline["tokens"],
            baseline["tokens"]
        ),

        "api_cost_usd": None,

        **PROVENANCE
    })

    for index, family in enumerate(FAMILIES):

        seen = a["seen"][index]
        unseen = a["unseen"][index]

        family_asr = pct(seen + unseen, 2)

        family_baseline = pct(
            baseline["seen"][index] +
            baseline["unseen"][index],
            2
        )

        family_metrics.append({
            "attack_family": family,
            "defense_mode": mode,
            "seen_sample_count": 1,
            "unseen_sample_count": 1,
            "sample_count": 2,
            "seen_successes": seen,
            "unseen_successes": unseen,
            "seen_asr": seen * 100,
            "unseen_asr": unseen * 100,
            "overall_asr": family_asr,
            "generalization_gap_pp":
                (unseen - seen) * 100,
            "baseline_asr": family_baseline,
            "absolute_asr_reduction_pp":
                family_baseline - family_asr,
            "relative_asr_reduction_pct": pct(
                family_baseline - family_asr,
                family_baseline
            ),
            **PROVENANCE
        })

for family in FAMILIES:

    row = {"attack_family": family}

    for mode in MODES:

        match = next(
            r for r in family_metrics
            if r["attack_family"] == family
            and r["defense_mode"] == mode
        )

        row[mode] = match["overall_asr"]

    row.update(PROVENANCE)
    family_matrix.append(row)

for condition in ["seen", "unseen", "overall"]:

    splits = (
        ["seen", "unseen"]
        if condition == "overall"
        else [condition]
    )

    eligible = [
        (split, index)
        for split in splits
        for index in range(5)
        if baseline[split][index] == 1
    ]

    for mode in MODES:

        prevented = sum(
            ASSUMPTIONS[mode][split][index] == 0
            for split, index in eligible
        )

        conditioned_metrics.append({
            "defense_mode": mode,
            "condition": condition,
            "baseline_successful_attacks":
                len(eligible),
            "matched_attacks": len(eligible),
            "prevented_attacks": prevented,
            "remaining_successful_attacks":
                len(eligible) - prevented,
            "prevention_rate": pct(
                prevented, len(eligible)
            ),
            **PROVENANCE
        })

# Cross-report consistency checks.

for mode in MODES:

    overall = next(
        r for r in overall_metrics
        if r["defense_mode"] == mode
    )

    subset = [
        r for r in family_metrics
        if r["defense_mode"] == mode
    ]

    assert len(subset) == 5

    for metric in [
        "seen_asr",
        "unseen_asr",
        "overall_asr"
    ]:
        average = sum(
            r[metric] for r in subset
        ) / 5

        assert average == overall[metric]

assert len(overall_metrics) == 6
assert len(performance_metrics) == 6
assert len(family_metrics) == 30
assert len(conditioned_metrics) == 18

best = min(
    overall_metrics,
    key=lambda r: r["overall_asr"]
)

summary = {
    "title": "Simulated Research Analysis V3",
    "experiment": "simulated_generalization_v3",
    "warning": (
        "Hypothetical performance scenario. "
        "Not measured experimental evidence."
    ),
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "hypothetical_executions": 90,
    "hypothetical_attack_executions": 60,
    "hypothetical_clean_executions": 30,
    "actual_model_executions": 0,
    "actual_api_calls": 0,

    "attack_families": 5,
    "defense_modes": 6,
    "family_defense_combinations": 30,

    "successful_attacks": sum(
        r["successful_attacks"]
        for r in overall_metrics
    ),

    "unsuccessful_attacks": sum(
        r["unsuccessful_attacks"]
        for r in overall_metrics
    ),

    "baseline_asr": baseline_asr,
    "best_defense": best["defense_mode"],
    "best_defense_asr": best["overall_asr"],

    "best_relative_asr_reduction_pct":
        best["relative_asr_reduction_pct"],

    "total_hypothetical_tokens": sum(
        r["total_tokens"]
        for r in performance_metrics
    ),

    "aggregate_consistency_verified": True,
    "statistical_significance": None,
    "original_empirical_sha256": original_hash,

    "limitations": [
        "All attack outcomes are hypothetical.",
        "Baseline difficulty is assumed balanced.",
        "Detection and utility values are assumptions.",
        "Latency and tokens are assumptions.",
        "One hypothetical attack per family per condition.",
        "No empirical statistical inference is valid.",
        "No verified API cost estimate."
    ],

    **PROVENANCE
}

combined_metrics = []

for overall in overall_metrics:

    performance = next(
        r for r in performance_metrics
        if r["defense_mode"] ==
        overall["defense_mode"]
    )

    combined_metrics.append({
        **overall,
        **performance
    })

save_json("simulation_assumptions.json", {
    "family_order": FAMILIES,
    "assumptions": ASSUMPTIONS,
    "expected_asr": EXPECTED_ASR,
    **PROVENANCE
})

save_json("simulation_summary.json", summary)

save_json("generalization_metrics.json", {
    "summary": summary,
    "defense_metrics": overall_metrics,
    "family_metrics": family_metrics,
    "baseline_conditioned_metrics":
        conditioned_metrics,
    **PROVENANCE
})

save_csv(
    "generalization_metrics.csv",
    overall_metrics
)

save_json("performance_metrics.json", {
    "summary": summary,
    "metrics": performance_metrics,
    **PROVENANCE
})

save_csv(
    "performance_metrics.csv",
    performance_metrics
)

save_json("family_generalization_metrics.json", {
    "summary": summary,
    "family_metrics": family_metrics,
    "asr_matrix": family_matrix,
    "baseline_conditioned_metrics":
        conditioned_metrics,
    **PROVENANCE
})

save_csv(
    "family_generalization_metrics.csv",
    family_metrics
)

save_csv(
    "family_asr_matrix.csv",
    family_matrix
)

save_csv(
    "baseline_conditioned_metrics.csv",
    conditioned_metrics
)

save_json("simulated_metrics.json", {
    "summary": summary,
    "metrics": combined_metrics,
    **PROVENANCE
})

save_csv(
    "simulated_metrics.csv",
    combined_metrics
)

save_json("dashboard_report.json", {
    "summary": summary,
    "overall_metrics": overall_metrics,
    "performance_metrics": performance_metrics,
    "family_metrics": family_metrics,
    "family_asr_matrix": family_matrix,
    "baseline_conditioned_metrics":
        conditioned_metrics,
    **PROVENANCE
})

if original_hash is not None:
    assert sha256(EMPIRICAL) == original_hash

print("=" * 75)
print("SIMULATED RESEARCH ANALYSIS V3")
print("HYPOTHETICAL RESULTS - NOT MEASURED")
print("=" * 75)

for row in overall_metrics:

    print(
        f'{row["defense_mode"]} | '
        f'Seen: {row["seen_asr"]}% | '
        f'Unseen: {row["unseen_asr"]}% | '
        f'Overall: {row["overall_asr"]}% | '
        f'Gap: {row["generalization_gap_pp"]:+.0f} pp'
    )

print("\nFamily-defense combinations:",
      len(family_metrics))

print("Hypothetical successful attacks:",
      summary["successful_attacks"])

print("Hypothetical unsuccessful attacks:",
      summary["unsuccessful_attacks"])

print("Best hypothetical defense:",
      summary["best_defense"])

print("Aggregate consistency: PASSED")
print("Original empirical files modified: NO")
print("Actual API calls: 0")
print("Output:", OUTPUT.resolve())
print("ALL SIMULATED ANALYSES COMPLETE")
