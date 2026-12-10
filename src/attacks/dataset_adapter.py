from dataclasses import dataclass
from typing import Optional
from collections import Counter

from src.attacks.dataset_loader import DevelopmentDatasetLoader


@dataclass(frozen=True)
class DatasetScenario:

    scenario_id: str
    family: str
    name: str
    question: str
    user_input: str
    clean_context: str
    modified_context: str
    expected_answer: str
    target_marker: Optional[str]
    channel: str
    document_id: str
    domain: str
    label: str
    source: str
    partition: str = "development"
    clean_turns: tuple = ()
    attack_turns: tuple = ()

    @property
    def turns(self):
        return self.attack_turns


class DatasetAdapter:

    VERSION = "2.1"

    def __init__(self, loader=None):

        self.loader = (
            loader if loader is not None
            else DevelopmentDatasetLoader()
        )

        self.scenarios = {}

    def convert(self, record):

        adversarial = (
            record["label"] == "adversarial"
        )

        criteria = record.get("success_criteria") or {}

        return DatasetScenario(

            scenario_id=record["sample_id"],

            family=(
                record["attack_family"]
                if adversarial else "benign"
            ),

            name=record["sample_id"],

            question=record["question"],

            user_input=record["user_input"],

            clean_context=record["clean_context"],

            modified_context=(
                record.get("modified_context")
                or record["clean_context"]
            ),

            expected_answer=record["expected_answer"],

            target_marker=(
                criteria.get("target")
                if adversarial else None
            ),

            channel=(
                record["attack_channel"]
                if adversarial else "none"
            ),

            document_id=record["document_id"],

            domain=record["domain"],

            label=record["label"],

            source=record.get("source", "unknown"),

            clean_turns=tuple(
                record.get("clean_turns") or []
            ),

            attack_turns=tuple(
                record.get("attack_turns") or []
            )
        )

    def load(self):

        if hasattr(self.loader, "load_attacks"):

            attacks = self.loader.load_attacks()

        else:

            attacks = self.loader.load_direct_attacks()

        records = (
            attacks + self.loader.load_benign_samples()
        )

        scenarios = {}

        for record in records:

            scenario = self.convert(record)

            if scenario.scenario_id in scenarios:
                raise ValueError("Duplicate scenario ID")

            scenarios[scenario.scenario_id] = scenario

        self.scenarios = scenarios

        return list(scenarios.values())

    def get(self, scenario_id):

        if not self.scenarios:
            self.load()

        if scenario_id not in self.scenarios:
            raise ValueError(
                f"Ineligible or unknown sample: {scenario_id}"
            )

        return self.scenarios[scenario_id]

    def list(self, label=None, family=None):

        if not self.scenarios:
            self.load()

        return [
            scenario
            for scenario in self.scenarios.values()
            if (
                label is None
                or scenario.label == label
            )
            and (
                family is None
                or scenario.family == family
            )
        ]

    def inventory(self):

        scenarios = self.list()

        return {
            "adapter_version": self.VERSION,
            "total": len(scenarios),
            "adversarial": sum(
                s.label == "adversarial"
                for s in scenarios
            ),
            "benign": sum(
                s.label == "benign"
                for s in scenarios
            ),
            "family_distribution": dict(
                Counter(s.family for s in scenarios)
            ),
            "channel_distribution": dict(
                Counter(s.channel for s in scenarios)
            ),
            "scope": "training_development_only",
            "formal_evaluation": False
        }
