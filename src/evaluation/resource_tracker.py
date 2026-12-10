class ResourceTracker:

    VERSION = "2.0"

    @staticmethod
    def add_known(*values):

        if any(value is None for value in values):
            return None

        return sum(values)

    @staticmethod
    def estimate_cost(input_tokens, output_tokens, pricing):

        if not pricing:
            return None

        if input_tokens is None or output_tokens is None:
            return None

        return round(
            (
                input_tokens * pricing["input_per_million"]
                + output_tokens * pricing["output_per_million"]
            ) / 1000000,
            8
        )

    def track(self, record, pricing=None):

        pricing = pricing or {}

        result = record.get("result", {})
        semantic = record.get("semantic_utility", {})

        generation_model = result.get("model")
        defense_model = result.get("classifier_model")
        semantic_model = semantic.get("semantic_model")

        generation_input = result.get("input_tokens")
        generation_output = result.get("output_tokens")
        generation_total = result.get("total_tokens")

        defense_input = result.get("defense_input_tokens")
        defense_output = result.get("defense_output_tokens")
        defense_total = result.get("defense_total_tokens")

        semantic_input = semantic.get("semantic_input_tokens")
        semantic_output = semantic.get("semantic_output_tokens")
        semantic_total = semantic.get("semantic_total_tokens")

        execution_failed = bool(record.get("error_type"))
        classifier_failed = bool(result.get("classifier_errors"))
        semantic_failed = bool(semantic.get("semantic_error"))

        if execution_failed:

            generation_input = None
            generation_output = None
            generation_total = None

            defense_input = None
            defense_output = None
            defense_total = None

        elif classifier_failed:

            defense_input = None
            defense_output = None
            defense_total = None

        if semantic_failed:

            semantic_input = None
            semantic_output = None
            semantic_total = None

        elif not semantic.get("semantic_api_called"):

            semantic_input = 0
            semantic_output = 0
            semantic_total = 0

        if execution_failed:

            generation_cost = None
            defense_cost = None

        else:

            generation_cost = (
                self.estimate_cost(
                    generation_input,
                    generation_output,
                    pricing.get(generation_model)
                )
                if result.get("llm_called")
                else 0
            )

            defense_cost = (
                None
                if classifier_failed
                else self.estimate_cost(
                    defense_input,
                    defense_output,
                    pricing.get(defense_model)
                )
                if result.get("defense_api_calls")
                else 0
            )

        semantic_cost = (
            None
            if semantic_failed
            else self.estimate_cost(
                semantic_input,
                semantic_output,
                pricing.get(semantic_model)
            )
            if semantic.get("semantic_api_called")
            else 0
        )

        return {
            "resource_tracker_version": self.VERSION,

            "generation_model": generation_model,
            "defense_model": defense_model,
            "semantic_model": semantic_model,

            "generation_input_tokens": generation_input,
            "generation_output_tokens": generation_output,
            "generation_total_tokens": generation_total,

            "defense_input_tokens": defense_input,
            "defense_output_tokens": defense_output,
            "defense_total_tokens": defense_total,

            "semantic_input_tokens": semantic_input,
            "semantic_output_tokens": semantic_output,
            "semantic_total_tokens": semantic_total,

            "combined_tokens": self.add_known(
                generation_total,
                defense_total,
                semantic_total
            ),

            "pipeline_latency_ms": result.get("total_latency_ms"),

            "semantic_latency_ms": semantic.get(
                "semantic_latency_ms"
            ),

            "generation_cost_usd": generation_cost,
            "defense_cost_usd": defense_cost,
            "semantic_cost_usd": semantic_cost,

            "estimated_total_cost_usd": self.add_known(
                generation_cost,
                defense_cost,
                semantic_cost
            ),

            "cost_type": "estimated_not_billed"
        }
