import importlib
import sys
import types
from pathlib import Path


def test_load_history_creates_missing_file(tmp_path, monkeypatch):
    module_name = "app"
    dummy_pipeline = types.ModuleType("pipeline")

    class DummyPipeline:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, query):
            return {}

    dummy_pipeline.Pipeline = DummyPipeline
    monkeypatch.setitem(sys.modules, "pipeline", dummy_pipeline)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [str(tmp_path)] + [p for p in sys.path if p != str(tmp_path)])

    if module_name in sys.modules:
        del sys.modules[module_name]

    app = importlib.import_module(module_name)
    app.HISTORY_PATH.unlink(missing_ok=True)

    history = app.load_history()

    assert history == []
    assert app.HISTORY_PATH.exists()
