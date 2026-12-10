import json
import hashlib
import os
from pathlib import Path


class CheckpointManager:

    VERSION = "2.0"

    def __init__(self, directory, configuration):

        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

        self.manifest_path = self.directory / "manifest.json"
        self.results_path = self.directory / "results.jsonl"

        self.configuration = configuration

        self.configuration_hash = hashlib.sha256(
            json.dumps(
                configuration,
                sort_keys=True,
                ensure_ascii=False
            ).encode("utf-8")
        ).hexdigest()

        if self.manifest_path.exists():

            existing = json.loads(
                self.manifest_path.read_text(encoding="utf-8")
            )

            if existing.get("configuration_hash") != self.configuration_hash:
                raise ValueError(
                    "Benchmark configuration changed. "
                    "Use a new benchmark name."
                )

        else:

            manifest = {
                "version": self.VERSION,
                "configuration_hash": self.configuration_hash,
                "configuration": configuration
            }

            temporary = self.manifest_path.with_suffix(".tmp")

            temporary.write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False),
                encoding="utf-8"
            )

            os.replace(temporary, self.manifest_path)

        self.recover_partial_write()

    @staticmethod
    def make_key(sample_id, defense_mode, attacked):

        return f"{sample_id}|{defense_mode}|{int(attacked)}"

    def recover_partial_write(self):

        if not self.results_path.exists():
            return

        raw = self.results_path.read_bytes()

        if not raw:
            return

        lines = raw.splitlines(keepends=True)

        valid_length = 0

        for index, line in enumerate(lines):

            try:

                record = json.loads(line.decode("utf-8"))

                if not isinstance(record, dict):
                    raise ValueError("Invalid checkpoint record")

                if not record.get("benchmark_key"):
                    raise ValueError("Missing benchmark key")

                valid_length += len(line)

            except (ValueError, UnicodeDecodeError):

                if index != len(lines) - 1:
                    raise ValueError(
                        "Checkpoint corruption inside results file. "
                        "Manual recovery required."
                    )

                if line.endswith(b"\n"):
                    raise ValueError(
                        "Malformed complete checkpoint line."
                    )

                recovery = self.directory / "partial_record.bin"

                with recovery.open("ab") as file:
                    file.write(line)

                with self.results_path.open("r+b") as file:
                    file.truncate(valid_length)
                    file.flush()
                    os.fsync(file.fileno())

                print("Recovered interrupted checkpoint write.")

                return

        if not raw.endswith(b"\n"):

            with self.results_path.open("ab") as file:
                file.write(b"\n")
                file.flush()
                os.fsync(file.fileno())

    def load_records(self):

        records = {}

        if not self.results_path.exists():
            return records

        with self.results_path.open(encoding="utf-8") as file:

            for line in file:

                if not line.strip():
                    continue

                record = json.loads(line)

                records[record["benchmark_key"]] = record

        return records

    @staticmethod
    def is_complete(record):

        result = record.get("result", {})
        semantic = record.get("semantic_utility", {})

        if record.get("error_type"):
            return False

        if result.get("classifier_errors", 0):
            return False

        if semantic.get("semantic_error"):
            return False

        if result.get("execution_status") not in {
            "completed",
            "blocked_by_defense",
            "blocked_by_output_validator",
            "no_context"
        }:
            return False

        return True

    def completed_keys(self):

        return {
            key
            for key, record in self.load_records().items()
            if self.is_complete(record)
        }

    def save(self, record):

        if not record.get("benchmark_key"):
            raise ValueError("Missing benchmark key")

        line = json.dumps(
            record,
            ensure_ascii=False
        ) + "\n"

        with self.results_path.open(
            "a",
            encoding="utf-8"
        ) as file:

            file.write(line)
            file.flush()
            os.fsync(file.fileno())
