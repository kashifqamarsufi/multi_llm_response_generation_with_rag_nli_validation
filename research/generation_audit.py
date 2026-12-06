"""Audit length-limit and echo effects on published raw records without calling a model."""
import argparse
from collections import Counter
import json
from pathlib import Path

from research.runner import read_jsonl


def audit(archive):
    comparison = archive / "comparison"
    calls = read_jsonl(comparison / "calls.jsonl")
    rows = read_jsonl(comparison / "results.jsonl")
    offset = 0
    attempts = Counter()
    for r in rows:
        n = r["details"]["model_calls"]
        selected = calls[offset:offset + n]
        offset += n
        for attempt, call in zip(r["details"].get("attempts", []), selected):
            if attempt["model"] != call["model"]:
                raise ValueError("Call order differs from the result trace")
            reason = call.get("done_reason") or call.get("error_type")
            attempts[f"{attempt['reason']}/{reason}"] += 1
    if offset != len(calls):
        raise ValueError("Unmatched calls")
    history = json.loads((archive / "dashboard/history.json").read_bytes())["history"]
    echoes = []
    for attempt in history:
        candidates = [s for group in attempt["responses"].values() for s in group]
        echoes.append({"attempt": attempt["attempt"], "candidates": len(candidates),
                       "echoed_template": sum(s.strip().startswith("Previous candidate:") and
                                              "Evidence:" in s for s in candidates)})
    return {"recorded_calls": len(calls), "length_limited": sum(c.get("done_reason")=="length" for c in calls),
            "verified_attempts": dict(attempts), "dashboard": echoes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(audit(parser.parse_args().archive), indent=2))
