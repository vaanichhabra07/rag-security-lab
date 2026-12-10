import time
import random


class RetryHandler:

    VERSION = "2.0"

    RETRYABLE_ERRORS = {
        "RateLimitError",
        "APITimeoutError",
        "APIConnectionError",
        "InternalServerError",
        "ServiceUnavailable",
        "TimeoutError",
        "ConnectionError",
        "ResourceExhausted",
        "DeadlineExceeded"
    }

    def __init__(
        self,
        max_attempts=3,
        initial_delay=5,
        maximum_delay=60,
        sleep_function=None
    ):

        if max_attempts < 1:
            raise ValueError("Invalid maximum attempts")

        if initial_delay < 0 or maximum_delay < initial_delay:
            raise ValueError("Invalid retry delay")

        self.max_attempts = max_attempts
        self.initial_delay = initial_delay
        self.maximum_delay = maximum_delay
        self.sleep = sleep_function or time.sleep

    def is_retryable(self, error_type):

        return error_type in self.RETRYABLE_ERRORS

    def calculate_delay(self, attempt):

        delay = self.initial_delay * (2 ** (attempt - 1))

        jitter = random.uniform(0, delay * 0.1)

        return min(self.maximum_delay, delay + jitter)

    def execute(
        self,
        operation,
        error_extractor,
        on_attempt=None
    ):

        attempts = []

        for attempt in range(1, self.max_attempts + 1):

            start = time.perf_counter()

            record = operation()

            error = error_extractor(record)

            entry = {
                "attempt": attempt,
                "error_type": error,
                "latency_ms": round(
                    (time.perf_counter() - start) * 1000,
                    4
                ),
                "record": record
            }

            attempts.append(entry)

            if on_attempt is not None:
                on_attempt(entry)

            if not error:
                break

            if not self.is_retryable(error):
                break

            if attempt == self.max_attempts:
                break

            delay = self.calculate_delay(attempt)

            print(
                f"Temporary API failure: {error}. "
                f"Retrying in {delay:.2f} seconds."
            )

            self.sleep(delay)

        return record, attempts
