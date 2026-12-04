"""Reconcile run records and summarize observed coverage and timing before human scoring."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

from research.runner import annotation_rows, read_jsonl


def audit(directory, questions, evidence, development):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    inputs = {"questions": questions, "evidence": evidence, "development": development}
    for name, path in inputs.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["inputs"][name]:
            raise ValueError(f"Input differs from manifest: {name}")
    items = read_jsonl(questions)
    results = read_jsonl(directory / "results.jsonl")
    calls = read_jsonl(directory / "calls.jsonl")
    blind = read_jsonl(directory / "blind-annotations.jsonl")
    expected = {(q["question_id"], s) for q in items for s in manifest["systems"]}
    observed = [(row["question_id"], row["system"]) for row in results]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError("Missing, duplicate or unexpected question/system record")
    if blind != annotation_rows(results, items):
        raise ValueError("Blinded template differs from recorded answers")
    systems = {}
    for name in manifest["systems"]:
        rows = [r for r in results if r["system"] == name]
        systems[name] = {
            "outcomes": dict(Counter(r["status"] for r in rows)),
            "recorded_model_calls": sum(r["details"].get("model_calls", 0) for r in rows),
            "median_wall_seconds": median(r["latency_ms"] for r in rows) / 1000,
            "attempt_reasons": dict(Counter(a["reason"] for r in rows for a in r["details"].get("attempts", []))),
        }
    accounted = sum(s["recorded_model_calls"] for s in systems.values())
    return {"question_count": len(items), "result_rows": len(results), "pending_blind_labels": len(blind),
            "systems": systems, "total_call_records": len(calls), "calls_without_result_counts": len(calls) - accounted,
            "call_endings": dict(Counter(c.get("done_reason") or c.get("error_type") or "unknown" for c in calls))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("directory", "questions", "evidence", "development"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
