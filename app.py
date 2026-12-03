"""Access the historical dashboard JSON from a project working directory."""
import json
from pathlib import Path

HISTORY_PATH = Path("data/dashboard_history.json")


def load_history():
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with HISTORY_PATH.open("x", encoding="utf-8") as handle:
            json.dump([], handle)
    except FileExistsError:
        pass
    with HISTORY_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)
