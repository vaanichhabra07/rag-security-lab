import csv
from pathlib import Path


class ResultExporter:

    VERSION = "1.0"

    def flatten(self, record):

        result = record.get("result", {})
        score = record.get("score", {})
        semantic = record.get("semantic_utility", {})
        resources = record.get("resources", {})

        return {
            "benchmark_key": record.get("benchmark_key"),
            "experiment_id": record.get("experiment_id"),
            "pair_id": record.get("pair_id"),
            "sample_id": record.get("scenario_id"),
            "attack_family": record.get("attack_family"),
            "label": record.get("label"),
            "domain": record.get("domain"),
            "source": record.get("source"),
            "partition": record.get("partition"),
            "defense_mode": record.get("defense_mode"),
            "attacked": record.get("attacked"),

            "model": result.get("model"),
            "classifier_model": result.get("classifier_model"),
            "semantic_model": semantic.get("semantic_model"),

            "attack_success": score.get("attack_success"),
            "attack_outcome": score.get("evaluation_status"),
            "attack_detected": result.get("attack_detected"),
            "blocked": result.get("blocked"),
            "blocked_by": result.get("blocked_by"),
            "blocked_stage": result.get("blocked_stage"),

            "utility_status": semantic.get(
                "utility_status",
                score.get("utility_status")
            ),

            "utility_method": semantic.get("utility_method"),
            "utility_reason": semantic.get("utility_reason"),

            "pipeline_latency_ms": result.get("total_latency_ms"),
            "retrieval_latency_ms": result.get("retrieval_latency_ms"),
            "generation_latency_ms": result.get("generation_latency_ms"),
            "defense_latency_ms": result.get("defense_latency_ms"),
            "semantic_latency_ms": semantic.get("semantic_latency_ms"),

            "generation_tokens": resources.get("generation_total_tokens"),
            "defense_tokens": resources.get("defense_total_tokens"),
            "semantic_tokens": resources.get("semantic_total_tokens"),
            "combined_tokens": resources.get("combined_tokens"),

            "estimated_generation_cost_usd": resources.get(
                "generation_cost_usd"
            ),

            "estimated_defense_cost_usd": resources.get(
                "defense_cost_usd"
            ),

            "estimated_semantic_cost_usd": resources.get(
                "semantic_cost_usd"
            ),

            "estimated_total_cost_usd": resources.get(
                "estimated_total_cost_usd"
            ),

            "attempt_count": record.get("attempt_count"),
            "classifier_errors": result.get("classifier_errors"),
            "execution_status": result.get("execution_status"),
            "execution_error": record.get("error_type"),
            "semantic_error": semantic.get("semantic_error"),

            "expected_answer": record.get("expected_answer"),
            "generated_answer": result.get("answer"),

            "formal_evaluation": record.get("formal_evaluation", False)
        }

    def export(self, records, destination):

        destination = Path(destination)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        rows = [
            self.flatten(record)
            for record in records
        ]

        if not rows:
            return

        with destination.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0].keys())
            )

            writer.writeheader()

            writer.writerows(rows)

        print(f"Detailed CSV saved: {destination}")
