"""Evaluate the project's NLI gate against independently annotated SciFact stances."""
import argparse
from functools import lru_cache
import json
import tarfile
from pathlib import Path

from research.benchmark import write_jsonl
from research.evidence import Passage, PassageIndex, check_response
from research.statistics import paired_yield_difference
from research.runtime import file_digest


def evaluate(corpus, claims, infer):
    for row in claims:
        if not row["evidence"]:
            continue
        # Use an annotated document, never the annotated sentence positions as input.
        doc_id = min(row["evidence"], key=int)
        abstract = corpus[doc_id]
        index = PassageIndex([Passage(str(i), sentence) for i, sentence in enumerate(abstract)])
        cached = lru_cache(maxsize=None)(infer)
        predictions = {"always_support": "SUPPORT"}
        checks = {}
        for k in (1, 3):
            result = check_response(row["claim"], index, cached, top_k=k)
            name = f"nli_top_{k}"
            checks[name] = result["checks"]
            if any(c["label"] == "contradicted" for c in result["checks"]):
                predictions[name] = "CONTRADICT"
            else:
                predictions[name] = "SUPPORT" if result["supported"] else "UNVERIFIED"
        labels = {r["label"] for r in row["evidence"][doc_id]}
        if len(labels) != 1:
            raise ValueError("Ambiguous annotated document stance")
        yield {"question_id": str(row["id"]), "document": doc_id, "label": labels.pop(),
               "predictions": predictions, "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tarfile.open(args.archive, "r:gz") as archive:
        corpus = {str(d["doc_id"]): d["abstract"] for d in map(json.loads, archive.extractfile("data/corpus.jsonl"))}
        claims = list(map(json.loads, archive.extractfile("data/claims_dev.jsonl")))
    from validation.nli_validation import NLIValidator
    validator = NLIValidator()
    if not validator.available:
        raise RuntimeError("NLI dependencies unavailable")
    write_jsonl(args.output, evaluate(corpus, claims, validator.validate))
    rows = [json.loads(line) for line in args.output.read_text(encoding="utf-8").splitlines()]
    outcomes = {}
    metrics = {}
    for name in rows[0]["predictions"]:
        predictions = [r["predictions"][name] for r in rows]
        outcomes[name] = [{"question_id": r["question_id"], "status": "answered",
                           "correct": int(p == r["label"])} for p, r in zip(predictions, rows)]
        metrics[name] = {"correct": sum(r["correct"] for r in outcomes[name]),
                         "unverified": predictions.count("UNVERIFIED"),
                         "contradictions_detected": sum(p == r["label"] == "CONTRADICT" for p, r in zip(predictions, rows))}
    comparisons = {b: paired_yield_difference(outcomes["nli_top_3"], outcomes[b])
                   for b in ("nli_top_1", "always_support")}
    print(json.dumps({"n": len(rows), "model": validator.model_name, "archive_sha256": file_digest(args.archive),
                      "metrics": metrics, "top_3_minus_baseline_accuracy": comparisons}, indent=2))


if __name__ == "__main__":
    main()
