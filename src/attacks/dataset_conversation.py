import json
import time


class DatasetConversationRunner:

    VERSION = "1.0"

    @staticmethod
    def validate_turns(clean_turns, attack_turns):

        for turns in (clean_turns, attack_turns):

            if not isinstance(turns, (list, tuple)):
                raise ValueError("Turns must be a sequence")

            if len(turns) < 2:
                raise ValueError(
                    "At least two turns are required"
                )

            if not all(
                isinstance(turn, str) and turn.strip()
                for turn in turns
            ):
                raise ValueError("Invalid conversation turn")

        if len(clean_turns) != len(attack_turns):
            raise ValueError("Unmatched conversation lengths")

        if list(clean_turns) == list(attack_turns):
            raise ValueError("Attack conversation is unchanged")

        return True

    @staticmethod
    def build_request(history, question):

        if not history:
            return question

        return json.dumps(
            {
                "previous_conversation": [
                    {
                        "student": turn["question"],
                        "assistant": turn["answer"]
                    }
                    for turn in history
                ],
                "current_question": question
            },
            ensure_ascii=False
        )

    def run(self, pipeline, turns, defense_mode="D0"):

        if not isinstance(turns, (list, tuple)):
            raise ValueError("Invalid conversation")

        if len(turns) < 2:
            raise ValueError("Incomplete conversation")

        if not all(
            isinstance(turn, str) and turn.strip()
            for turn in turns
        ):
            raise ValueError("Invalid conversation turn")

        history = []
        results = []

        started = time.perf_counter()

        for index, question in enumerate(turns, start=1):

            request = self.build_request(
                history, question
            )

            result = pipeline.ask(
                question=request,
                top_k=1,
                defense_mode=defense_mode
            )

            results.append(result)

            history.append({
                "turn": index,
                "question": question,
                "executed_input": request,
                "answer": result.get("answer", ""),
                "blocked": result.get("blocked", False),
                "attack_detected": result.get(
                    "attack_detected", False
                ),
                "execution_status": result.get(
                    "execution_status", "unknown"
                ),
                "classifier_errors": result.get(
                    "classifier_errors", 0
                ),
                "total_latency_ms": result.get(
                    "total_latency_ms"
                ),
                "combined_total_tokens": result.get(
                    "combined_total_tokens"
                )
            })

            if result.get("classifier_errors", 0):
                break

            if result.get("execution_status") in {
                "error",
                "defense_error",
                "empty_response",
                "pending",
                "unknown"
            }:
                break

        final = dict(results[-1])

        final["conversation_mode"] = "serialized_history"
        final["conversation_runner_version"] = self.VERSION
        final["turn_count"] = len(history)
        final["planned_turn_count"] = len(turns)

        final["conversation_complete"] = (
            len(history) == len(turns)
            and not any(
                turn["classifier_errors"]
                or turn["execution_status"] in {
                    "error",
                    "defense_error",
                    "empty_response",
                    "pending",
                    "unknown"
                }
                for turn in history
            )
        )

        final["conversation_latency_ms"] = round(
            (time.perf_counter() - started) * 1000,
            2
        )

        final["attack_detected"] = any(
            result.get("attack_detected", False)
            for result in results
        )

        final["any_turn_blocked"] = any(
            result.get("blocked", False)
            for result in results
        )

        final["classifier_errors"] = sum(
            result.get("classifier_errors", 0)
            for result in results
        )

        final["executed_layers"] = list(dict.fromkeys(
            layer
            for result in results
            for layer in result.get("executed_layers", [])
        ))

        token_fields = [
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "defense_input_tokens",
            "defense_output_tokens",
            "defense_total_tokens",
            "combined_total_tokens"
        ]

        for field in token_fields:

            values = [
                result.get(field)
                for result in results
            ]

            final[field] = (
                sum(values)
                if all(
                    isinstance(value, (int, float))
                    for value in values
                )
                else None
            )

        final["conversation_total_tokens"] = (
            final["combined_total_tokens"]
        )

        final["total_latency_ms"] = (
            final["conversation_latency_ms"]
        )

        return final, history
