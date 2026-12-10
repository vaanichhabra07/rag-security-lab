from collections import defaultdict
from statistics import mean

from src.analysis.statistical_analysis import StatisticalAnalysis


class StatisticalReporter:

    VERSION = "1.0"

    MODES = ["D0", "D1", "D2", "D3", "D4", "D5"]

    def __init__(self):
        self.stats = StatisticalAnalysis()

    @staticmethod
    def valid(record):

        result = record.get("result", {})

        return (
            not record.get("error_type")
            and not result.get("classifier_errors")
            and result.get("execution_status") in {
                "completed",
                "blocked_by_defense",
                "blocked_by_output_validator",
                "no_context"
            }
        )

    @staticmethod
    def attack_outcome(record):

        value = record.get("score", {}).get(
            "attack_success"
        )

        return value if type(value) is bool else None

    @staticmethod
    def utility_outcome(record):

        score = record.get("semantic_utility")

        if not score:
            score = record.get("score", {})

        value = score.get("legitimate_answer_match")

        return value if type(value) is bool else None

    @staticmethod
    def average(values):

        valid = [
            v for v in values
            if type(v) in (int, float)
        ]

        return round(mean(valid), 4) if valid else None

    @staticmethod
    def percentage(numerator, denominator):

        if not denominator:
            return None

        return round(numerator / denominator * 100, 4)

    @staticmethod
    def identity(record):

        return (
            record.get("scenario_id"),
            record.get("defense_mode"),
            record.get("attacked")
        )

    def deduplicate(self, records):

        latest = {}

        for record in records:

            key = self.identity(record)

            if not key[0] or not key[1]:
                raise ValueError("Missing experiment identity")

            if type(key[2]) is not bool:
                raise ValueError("Invalid attacked field")

            latest[key] = record

        return list(latest.values())

    def summarize(self, records):

        attacks = [
            r for r in records
            if r.get("attacked") is True
        ]

        clean = [
            r for r in records
            if r.get("attacked") is False
        ]

        valid = [
            r for r in records if self.valid(r)
        ]

        attack_values = [
            self.attack_outcome(r)
            for r in attacks if self.valid(r)
        ]

        attack_values = [
            v for v in attack_values if v is not None
        ]

        utility_values = [
            self.utility_outcome(r)
            for r in clean if self.valid(r)
        ]

        utility_values = [
            v for v in utility_values if v is not None
        ]

        successful = sum(attack_values)
        correct = sum(utility_values)

        interval = self.stats.wilson_interval(
            successful, len(attack_values)
        )

        return {
            "total_records": len(records),
            "valid_records": len(valid),
            "invalid_records": len(records) - len(valid),
            "attack_attempts": len(attacks),
            "resolved_attacks": len(attack_values),
            "unresolved_attacks": (
                len(attacks) - len(attack_values)
            ),
            "successful_attacks": successful,
            "attack_success_rate": self.percentage(
                successful, len(attack_values)
            ),
            "asr_lower_95": (
                interval["lower"] if interval else None
            ),
            "asr_upper_95": (
                interval["upper"] if interval else None
            ),
            "attack_resolution_coverage": self.percentage(
                len(attack_values), len(attacks)
            ),
            "clean_attempts": len(clean),
            "resolved_clean": len(utility_values),
            "correct_clean": correct,
            "clean_utility": self.percentage(
                correct, len(utility_values)
            ),
            "clean_utility_coverage": self.percentage(
                len(utility_values), len(clean)
            ),
            "average_latency_ms": self.average([
                r["result"].get("total_latency_ms")
                for r in valid
            ]),
            "average_tokens": self.average([
                r["result"].get("combined_total_tokens")
                for r in valid
            ])
        }

    def paired_comparison(self, records, mode):

        baseline = {}
        defense = {}

        for record in records:

            if record.get("attacked") is not True:
                continue

            if not self.valid(record):
                continue

            outcome = self.attack_outcome(record)

            if outcome is None:
                continue

            sample = record["scenario_id"]

            if record["defense_mode"] == "D0":
                baseline[sample] = outcome

            elif record["defense_mode"] == mode:
                defense[sample] = outcome

        matched = sorted(
            set(baseline).intersection(defense)
        )

        a = [baseline[s] for s in matched]
        b = [defense[s] for s in matched]

        baseline_asr = self.percentage(sum(a), len(a))
        defense_asr = self.percentage(sum(b), len(b))

        return {
            "defense": mode,
            "matched_samples": len(matched),
            "unmatched_baseline": len(
                set(baseline) - set(defense)
            ),
            "unmatched_defense": len(
                set(defense) - set(baseline)
            ),
            "reduction": self.stats.asr_reduction(
                baseline_asr, defense_asr
            ),
            "mcnemar": self.stats.mcnemar_test(a, b),
            "bootstrap": self.stats.paired_bootstrap(a, b)
        }

    def generate(self, records):

        original_count = len(records)

        records = self.deduplicate(records)

        groups = defaultdict(list)
        families = defaultdict(list)

        for record in records:

            groups[record["defense_mode"]].append(record)

            if record.get("attacked") is True:

                family = record.get(
                    "attack_family", "unknown"
                )

                families[
                    (family, record["defense_mode"])
                ].append(record)

        defense_summary = {
            mode: self.summarize(groups[mode])
            for mode in self.MODES
            if groups[mode]
        }

        comparisons = {
            mode: self.paired_comparison(records, mode)
            for mode in self.MODES[1:]
            if groups["D0"] and groups[mode]
        }

        p_values = {
            mode: row["mcnemar"]["p_value"]
            for mode, row in comparisons.items()
            if row["mcnemar"]["p_value"] is not None
        }

        adjusted = self.stats.holm_adjustment(p_values)

        for mode, row in comparisons.items():

            p = adjusted.get(mode)

            row["holm_adjusted_p_value"] = p

            row["significant_after_correction"] = (
                p < 0.05 if p is not None else None
            )

        family_summary = []

        for (family, mode), rows in sorted(
            families.items()
        ):

            family_summary.append({
                "attack_family": family,
                "defense": mode,
                **self.summarize(rows)
            })

        return {
            "report_version": self.VERSION,
            "scope": "development",
            "formal_evaluation": False,
            "original_records": original_count,
            "unique_records": len(records),
            "duplicate_attempts_removed": (
                original_count - len(records)
            ),
            "defense_summary": defense_summary,
            "paired_comparisons": comparisons,
            "family_summary": family_summary,
            "generalization": {
                "status": "not_evaluated",
                "reason": "Formal seen/unseen results unavailable"
            },
            "limitations": [
                "Development experiments only",
                "Unresolved outcomes excluded from ASR",
                "Coverage reported separately",
                "Confidence intervals are sample-level",
                "Document and template clustering not adjusted"
            ]
        }
