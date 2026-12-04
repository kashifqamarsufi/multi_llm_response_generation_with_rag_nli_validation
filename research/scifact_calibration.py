"""Fit a SciFact stance threshold on calibration documents and score a locked holdout."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

from research.benchmark import key, write_jsonl
from research.runner import read_jsonl
from research.scifact_verification import evaluate
from research.statistics import paired_yield_difference
from research.runtime import file_digest

GRID = (0.5, 0.6, 0.7, 0.8, 0.9)


def partition(train, development, size=64):
    # The earlier review examined official dev. Reserve fresh train-source documents.
    def documents(row):
        return set(map(str, row.get("cited_doc_ids", []))) | set(row["evidence"])
    used_docs = set().union(*(documents(r) for r in development))
    seen = {key(r["claim"]) for r in development}
    rows = []
    def ordering(row):
        return hashlib.sha256(f"review-v1:{row['id']}".encode()).digest()
    for row in sorted(train, key=ordering):
        docs = documents(row)
        normalized = key(row["claim"])
        if not row["evidence"] or docs & used_docs or normalized in seen:
            continue
        rows.append(row)
        seen.add(normalized)
        used_docs.update(docs)
        if len(rows) == 2 * size:
            return rows[:size], rows[size:]
    raise ValueError("Insufficient disjoint documents")


def classify(checks, threshold):
    subsets = [c["evidence"] for c in checks]
    if any(s["contradiction"] >= threshold for scores in subsets for s in scores):
        return "CONTRADICT"
    if subsets and all(any(s["entailment"] >= threshold for s in scores) for scores in subsets):
        return "SUPPORT"
    return "UNVERIFIED"


def metrics(rows, threshold):
    preds = [classify(r["checks"]["nli_top_3"], threshold) for r in rows]
    return {"correct": sum(p == r["label"] for p, r in zip(preds, rows)),
            "unverified": preds.count("UNVERIFIED"), "n": len(rows)}


def main():
    from validation.nli_validation import NLIValidator
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with tarfile.open(args.archive) as tar:
        def read(name):
            return list(map(json.loads, tar.extractfile("data/" + name + ".jsonl")))
        corpus = {str(d["doc_id"]): d["abstract"] for d in read("corpus")}
        cal, test = partition(read("claims_train"), read("claims_dev"))
    manifest = {"calibration": [r["id"] for r in cal], "holdout": [r["id"] for r in test],
                "archive_sha256": file_digest(args.archive), "grid": GRID,
                "objective": "maximum calibration count correct; larger threshold wins ties"}
    def save(name, value):
        with (args.out / name).open("x", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2)
    save("partition.json", manifest)
    model = NLIValidator()
    if not model.available:
        raise RuntimeError("NLI unavailable")
    def run(name, rows):
        path = args.out / (name + ".jsonl")
        write_jsonl(path, evaluate(corpus, rows, model.validate))
        return read_jsonl(path)
    cal = run("calibration", cal)
    scores = {t: metrics(cal, t) for t in GRID}
    chosen = max(GRID, key=lambda t: (scores[t]["correct"], t))
    majority = max(("SUPPORT", "CONTRADICT"), key=lambda s: sum(r["label"] == s for r in cal))
    save("selection.json", {"threshold": chosen, "calibration": scores, "majority": majority})
    test = run("holdout", test)
    def outcomes(pred):
        return [{"question_id": r["question_id"], "status": "answered", "correct": int(pred(r) == r["label"])} for r in test]
    def predicted(t):
        return outcomes(lambda r: classify(r["checks"]["nli_top_3"], t))
    after = predicted(chosen)
    baseline = outcomes(lambda r: majority)
    save("report.json", {"checkpoint": model.model_name, "default": metrics(test, 0.8),
         "selected": metrics(test, chosen), "majority_correct": sum(r["correct"] for r in baseline),
         "vs_default": paired_yield_difference(after, predicted(0.8)),
         "vs_majority": paired_yield_difference(after, baseline)})


if __name__ == "__main__":
    main()
