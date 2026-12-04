"""Generate raw answers first, then join independent labels in a separate step."""
import hashlib
import json
import random
import re
import time
import unicodedata
from pathlib import Path


def key(question):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", question).casefold()).strip()


def held_out(source, development, count, seed=42):
    if count < 1:
        raise ValueError("count must be positive")
    used = {key(q) for q in development}
    pool = {}
    for row in source:
        q = row["question"]
        normalized = key(q)
        if normalized and normalized not in used:
            pool.setdefault(normalized, row)
    if len(pool) < count:
        raise ValueError(f"Only {len(pool)} disjoint questions available")
    chosen = random.Random(seed).sample(sorted(pool), count)
    return [{**pool[q], "question_id": hashlib.sha256(q.encode()).hexdigest()} for q in chosen]


def collect(questions, systems):
    """Systems receive only the question, never the reference answer."""
    for item in questions:
        for name, system in systems.items():
            start = time.perf_counter()
            try:
                output = system(item["question"])
                if isinstance(output, str):
                    output = {"response": output, "status": "answered"}
                response = output["response"]
                status = output["status"]
                valid_error = status == "error" and response == "" and isinstance(output.get("error"), str)
                if not valid_error and (not isinstance(response, str) or not response.strip() or status not in {"answered", "abstained"}):
                    raise ValueError("System returned an invalid candidate")
                details = output.get("details", {})
                json.dumps(details, allow_nan=False)
                error = output.get("error")
            except Exception as exc:
                response, status, details, error = "", "error", {}, str(exc)
            yield {"question_id": item["question_id"], "question": item["question"],
                   "system": name, "response": response, "status": status,
                   "latency_ms": (time.perf_counter() - start) * 1000,
                   "details": details, "error": error}


def write_jsonl(path, rows):
    # Refuse to overwrite a recorded run.
    with Path(path).open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()


def join_labels(rows, annotations):
    labels = {}
    for a in annotations:
        ident = a["question_id"], a["system"]
        if ident in labels or a["correct"] not in (0, 1):
            raise ValueError("Duplicate or invalid annotation")
        labels[ident] = a["correct"]
    required = {(r["question_id"], r["system"]) for r in rows if r["status"] != "error"}
    if labels.keys() != required:
        raise ValueError("Annotations must match all non-error candidates exactly")
    return [{**r, "correct": labels.get((r["question_id"], r["system"]))} for r in rows]
