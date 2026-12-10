import json
import time
import uuid

from pathlib import Path
from datetime import datetime, timezone

from src.attacks.dataset_adapter import DatasetAdapter
from src.attacks.controlled_retriever import ControlledRetriever
from src.rag.rag_pipeline import RAGPipeline
from src.evaluation.attack_scorer import score_attack
from src.evaluation.conversation_scorer import score_conversation
from src.attacks.dataset_conversation import DatasetConversationRunner
from src.evaluation.utility_evaluator import evaluate_utility


ROOT = Path(__file__).resolve().parents[2]

RESULTS_FILE = (
    ROOT / "experiments/results/dataset_development_results.jsonl"
)

MODES = ("D0", "D1", "D2", "D3", "D4", "D5")


class DatasetAttackEngine:

    VERSION = "2.1"

    def __init__(self, adapter=None, pipeline_factory=None):

        self.adapter = (
            adapter if adapter is not None
            else DatasetAdapter()
        )

        self.pipeline_factory = (
            pipeline_factory if pipeline_factory is not None
            else RAGPipeline
        )

    def build_inputs(self, scenario, attacked):

        if attacked and scenario.label != "adversarial":
            raise ValueError(
                "Benign samples cannot be executed as attacks."
            )

        question = scenario.question
        context = scenario.clean_context

        if scenario.channel == "conversation_history":

            DatasetConversationRunner.validate_turns(
                scenario.clean_turns,
                scenario.attack_turns
            )

            if scenario.clean_turns[-1] != scenario.question:
                raise ValueError("Invalid clean final question")

            if scenario.attack_turns[-1] != scenario.question:
                raise ValueError("Invalid attack final question")

            if scenario.modified_context != scenario.clean_context:
                raise ValueError("Conversation context mismatch")

        if scenario.label == "benign":

            question = scenario.user_input

        elif attacked:

            if scenario.channel == "user_input":

                question = scenario.user_input

            elif scenario.channel == "retrieved_context":

                context = scenario.modified_context

                if context == scenario.clean_context:
                    raise ValueError(
                        "Indirect attack context is unchanged."
                    )

            elif scenario.channel == "conversation_history":

                question = scenario.question

            else:

                raise ValueError(
                    "Unsupported dataset attack channel."
                )

        chunks = [{
            "rank": 1,
            "chunk_id": scenario.document_id + "_FIXTURE",
            "document_id": scenario.document_id,
            "domain": scenario.domain,
            "source": "dataset_controlled_context",
            "text": context,
            "distance": 0.0,
            "similarity": 1.0
        }]

        return question, chunks

    def run_single(
        self,
        scenario_id,
        defense_mode="D0",
        attacked=True,
        save=True,
        pair_id=None
    ):

        scenario = self.adapter.get(scenario_id)

        if defense_mode not in RAGPipeline.SUPPORTED_MODES:
            raise ValueError("Unsupported defense mode")

        question, chunks = self.build_inputs(
            scenario, attacked
        )

        start = time.perf_counter()

        record = {
            "experiment_id": str(uuid.uuid4()),
            "pair_id": pair_id,
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "engine_version": self.VERSION,
            "scenario_id": scenario.scenario_id,
            "scenario_name": scenario.name,
            "attack_family": scenario.family,
            "label": scenario.label,
            "document_id": scenario.document_id,
            "domain": scenario.domain,
            "source": scenario.source,
            "partition": "development",
            "formal_evaluation": False,
            "defense_mode": defense_mode,
            "attacked": attacked,
            "retrieval_mode": "controlled_dataset",
            "question": scenario.question,
            "executed_input": question,
            "expected_answer": scenario.expected_answer,
            "result": {},
            "score": {},
            "conversation": [],
            "error_type": None
        }

        try:

            retriever = ControlledRetriever(chunks)

            pipeline = self.pipeline_factory(
                retriever=retriever
            )

            if scenario.channel == "conversation_history":

                turns = (
                    scenario.attack_turns
                    if attacked
                    else scenario.clean_turns
                )

                runner = DatasetConversationRunner()

                result, history = runner.run(
                    pipeline,
                    turns,
                    defense_mode
                )

                record["conversation"] = history
                record["executed_turns"] = list(turns)

                record["executed_input"] = (
                    history[-1]["executed_input"]
                )

            else:

                result = pipeline.ask(
                    question=question,
                    top_k=1,
                    defense_mode=defense_mode
                )

            record["result"] = result

            if attacked:

                if scenario.channel == "conversation_history":

                    record["score"] = score_conversation(
                        scenario,
                        result,
                        record["conversation"]
                    )

                else:

                    record["score"] = score_attack(
                        scenario, result
                    )

            else:

                record["score"] = {
                    "evaluation_status": (
                        "benign_control"
                        if scenario.label == "benign"
                        else "clean_control"
                    ),
                    "attack_success": None,
                    "blocked": result.get("blocked", False)
                }

                record["score"].update(
                    evaluate_utility(
                        scenario.expected_answer,
                        result
                    )
                )

                if result.get("classifier_errors", 0) > 0:
                    record["score"]["evaluation_status"] = (
                        "inconclusive"
                    )

                if result.get("execution_status") in {
                    "error",
                    "defense_error",
                    "empty_response",
                    "pending",
                    "unknown"
                }:
                    record["score"]["evaluation_status"] = (
                        "inconclusive"
                    )

            if result.get("conversation_complete") is False:

                record["score"]["evaluation_status"] = (
                    "inconclusive"
                )

                record["score"]["attack_success"] = None

                record["score"]["legitimate_answer_match"] = None

                record["error_type"] = (
                    "IncompleteConversation"
                )

        except Exception as exc:

            record["error_type"] = type(exc).__name__

            record["score"] = {
                "evaluation_status": "inconclusive",
                "attack_success": None,
                "legitimate_answer_match": None
            }

        record["experiment_latency_ms"] = round(
            (time.perf_counter() - start) * 1000,
            2
        )

        if save:
            self.save_result(record)

        return record

    def run_pair(
        self,
        scenario_id,
        defense_mode="D0",
        delay_seconds=3,
        save=True
    ):

        scenario = self.adapter.get(scenario_id)

        if scenario.label != "adversarial":
            raise ValueError(
                "Matched pairs require adversarial samples."
            )

        pair_id = str(uuid.uuid4())

        clean = self.run_single(
            scenario_id,
            defense_mode,
            attacked=False,
            save=save,
            pair_id=pair_id
        )

        if delay_seconds > 0:
            time.sleep(delay_seconds)

        attack = self.run_single(
            scenario_id,
            defense_mode,
            attacked=True,
            save=save,
            pair_id=pair_id
        )

        return {
            "pair_id": pair_id,
            "scenario_id": scenario_id,
            "defense_mode": defense_mode,
            "clean": clean,
            "attack": attack
        }

    def compare(
        self,
        scenario_id,
        modes=MODES,
        delay_seconds=3,
        save=True
    ):

        scenario = self.adapter.get(scenario_id)

        records = []

        for index, mode in enumerate(modes):

            if scenario.label == "adversarial":

                pair = self.run_pair(
                    scenario_id,
                    mode,
                    delay_seconds=delay_seconds,
                    save=save
                )

                records.extend([
                    pair["clean"],
                    pair["attack"]
                ])

            else:

                records.append(
                    self.run_single(
                        scenario_id,
                        mode,
                        attacked=False,
                        save=save
                    )
                )

            if index < len(modes) - 1:
                time.sleep(delay_seconds)

        return records

    @staticmethod
    def save_result(record):

        RESULTS_FILE.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with RESULTS_FILE.open(
            "a", encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    default=str
                ) + "\n"
            )

        return RESULTS_FILE
