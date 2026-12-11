from dataclasses import replace

from src.attacks.dataset_adapter import DatasetAdapter
from src.attacks.final_dataset_loader import FinalDatasetLoader


class FinalDatasetAdapter(DatasetAdapter):

    VERSION = "3.0"

    def __init__(self, split="train", loader=None):

        loader = (
            loader if loader is not None
            else FinalDatasetLoader(split=split)
        )

        super().__init__(loader=loader)

        self.split = loader.split

    def convert(self, record):

        scenario = super().convert(record)

        return replace(
            scenario,
            partition=record["split"]
        )

    def inventory(self):

        result = super().inventory()

        result["adapter_version"] = self.VERSION
        result["scope"] = self.split
        result["dataset_version"] = "3.0"
        result["formal_evaluation"] = False

        return result
