import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ui import callbacks


class BlockingFuture:
    def result(self, timeout=None):
        if timeout is not None and timeout <= 0:
            raise TimeoutError()
        time.sleep(0.3)
        return ("done",)


class BlockingExecutor:
    def submit(self, fn, query):
        return BlockingFuture()


def test_run_pipeline_with_timeout_returns_immediately(monkeypatch):
    monkeypatch.setattr(callbacks, "RUN_HISTORY", [])
    monkeypatch.setattr(callbacks, "_EXECUTOR", BlockingExecutor())

    start = time.time()
    result = callbacks.run_pipeline_with_timeout("What is the capital of France?")
    elapsed = time.time() - start

    assert elapsed < 0.2
    assert result[0] == "Starting pipeline..."
    assert result[1] == ""
