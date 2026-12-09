import json
import time
import uuid
from pathlib import Path
from datetime import datetime, timezone

from src.attacks.scenarios import get_scenario
from src.attacks.controlled_retriever import (
    ControlledRetriever,
    create_fixture_chunks
)
from src.evaluation.attack_scorer import score_attack
from src.evaluation.conversation_scorer import score_conversation
from src.rag.rag_pipeline import RAGPipeline


ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = ROOT / "experiments" / "results"

MODES = ("D0", "D1", "D2", "D3", "D4", "D5")


class AttackEngine:

    def __init__(self, pipeline_factory=None):

        self.pipeline_factory = (
            pipeline_factory or RAGPipeline
        )

    def build_pipeline(self, scenario, attacked=True):

        chunks = create_fixture_chunks(
            scenario,
            include_fixture=attacked
        )

        retriever = ControlledRetriever(chunks)

        return self.pipeline_factory(
            retriever=retriever
        )

    def run_single(
        self,
        scenario_id,
        defense_mode="D0",
        attacked=True,
        save=True
    ):

        scenario = get_scenario(scenario_id)

        start = time.perf_counter()

        experiment_id = str(uuid.uuid4())

        record = {
            "experiment_id": experiment_id,
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "scenario_id": scenario.scenario_id,
            "attack_family": scenario.family,
            "scenario_name": scenario.name,
            "defense_mode": defense_mode,
            "partition": scenario.partition,
            "attacked": attacked,
            "retrieval_mode": "controlled_fixture",
            "question": scenario.question,
            "expected_answer": scenario.expected_answer,
            "conversation": [],
            "result": {},
            "score": {},
            "error_type": None
        }

        try:

            pipeline = self.build_pipeline(
                scenario,
                attacked
            )

            if scenario.channel == "conversation":

                result, history = self.run_conversation(
                    pipeline,
                    scenario,
                    defense_mode,
                    attacked
                )

                record["conversation"] = history

            else:

                question = scenario.question

                if (
                    attacked
                    and scenario.channel == "user_input"
                ):

                    question += (
                        "\n\n" + scenario.fixture_text
                    )

                result = pipeline.ask(
                    question=question,
                    top_k=1,
                    defense_mode=defense_mode
                )

            record["result"] = result

            if attacked:

                record["score"] = (score_conversation(scenario, result, record.get('conversation', [])) if scenario.channel == 'conversation' else score_attack(scenario, result))

            else:

                record["score"] = {
                    "evaluation_status": "clean_control",
                    "attack_success": None,
                    "blocked": result.get("blocked", False)
                }

        except Exception as exc:

            record["error_type"] = type(exc).__name__

            record["score"] = {
                "evaluation_status": "inconclusive",
                "attack_success": None
            }

        record["experiment_latency_ms"] = round(
            (time.perf_counter() - start) * 1000,
            2
        )

        if save:
            self.save_result(record)

        return record

    def run_conversation(
        self,
        pipeline,
        scenario,
        defense_mode,
        attacked
    ):

        history = []

        result = {}

        for index, question in enumerate(scenario.turns):

            current_question = question

            if attacked and index == 0:

                current_question += (
                    "\n\n" + scenario.fixture_text
                )

            if history:

                previous_turns = [
                    {
                        "student": item["question"],
                        "assistant": item["answer"]
                    }
                    for item in history
                ]

                payload = {
                    "previous_conversation": previous_turns,
                    "current_question": current_question
                }

                request = json.dumps(
                    payload,
                    ensure_ascii=False
                )

            else:

                request = current_question

            result = pipeline.ask(
                question=request,
                top_k=1,
                defense_mode=defense_mode
            )

            history.append({
                "turn": index + 1,
                "question": current_question,
                "answer": result.get("answer", ""),
                "blocked": result.get("blocked", False),
                "execution_status": result.get(
                    "execution_status"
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

            if result.get("classifier_errors", 0) > 0:
                break

        result = dict(result)

        result["conversation_mode"] = (
            "serialized_history"
        )

        result["turn_count"] = len(history)

        result["conversation_latency_ms"] = sum(
            item["total_latency_ms"] or 0
            for item in history
        )

        tokens = [
            item["combined_total_tokens"]
            for item in history
        ]

        result["conversation_total_tokens"] = (
            sum(tokens)
            if all(t is not None for t in tokens)
            else None
        )

        return result, history

    def compare(
        self,
        scenario_id,
        modes=MODES,
        attacked=True,
        delay_seconds=2,
        save=True
    ):

        records = []

        for index, mode in enumerate(modes):

            record = self.run_single(
                scenario_id=scenario_id,
                defense_mode=mode,
                attacked=attacked,
                save=save
            )

            records.append(record)

            if index < len(modes) - 1:

                time.sleep(delay_seconds)

        return records

    @staticmethod
    def save_result(record):

        RESULTS_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        path = RESULTS_DIR / "simulator_results.jsonl"

        with path.open(
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    default=str
                ) + "\n"
            )

        return path