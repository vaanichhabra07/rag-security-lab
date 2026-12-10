import json
import hashlib
from pathlib import Path


class CheckpointManager:

    VERSION = "1.0"

    def __init__(self, directory, configuration):

        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

        self.manifest = self.directory / "manifest.json"
        self.results = self.directory / "results.jsonl"

        canonical = json.dumps(
            configuration,
            sort_keys=True,
            ensure_ascii=False
        )

        self.configuration_hash = hashlib.sha256(
            canonical.encode("utf-8")
        ).hexdigest()

        if self.manifest.exists():

            previous = json.loads(
                self.manifest.read_text(encoding="utf-8")
            )

            if previous["configuration_hash"] != self.configuration_hash:
                raise ValueError(
                    "Benchmark configuration changed. "
                    "Use a new benchmark directory."
                )

        else:

            self.manifest.write_text(
                json.dumps({
                    "version": self.VERSION,
                    "configuration_hash": self.configuration_hash,
                    "configuration": configuration
                }, indent=2),
                encoding="utf-8"
            )

    @staticmethod
    def make_key(sample_id, defense_mode, attacked):

        return (
            f"{sample_id}|{defense_mode}|"
            f"{int(attacked)}"
        )

    def load_records(self):

        if not self.results.exists():
            return []

        records = {}

        with self.results.open(encoding="utf-8") as file:

            for line in file:

                if not line.strip():
                    continue

                record = json.loads(line)
                records[record["benchmark_key"]] = record

        return list(records.values())

    def completed_keys(self):

        return {
            record["benchmark_key"]
            for record in self.load_records()
        }

    def save(self, record):

        with self.results.open(
            "a", encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    default=str
                ) + "\n"
            )

            file.flush()

            import os
            os.fsync(file.fileno())
