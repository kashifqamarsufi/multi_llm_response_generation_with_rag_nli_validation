"""Compare rationale selection within SciFact's annotated evidence documents."""
import argparse
import json
import tarfile
from pathlib import Path

from research.benchmark import write_jsonl
from research.evidence import Passage, PassageIndex, tokens
from research.runtime import file_digest
from research.statistics import paired_yield_difference


def evaluate(corpus, claims):
    documents = {str(doc["doc_id"]): doc["abstract"] for doc in corpus}
    for claim in claims:
        evidence = claim["evidence"]
        if not evidence:
            continue
        terms = tokens(claim["claim"])
        hits = {"overlap": False, "idf": False}
        for doc_id, rationales in evidence.items():
            sentences = documents[doc_id]
            passages = [Passage(str(i), sentence) for i, sentence in enumerate(sentences)]
            overlap = sorted(passages, key=lambda p: len(terms & tokens(p.text)), reverse=True)
            selected = {
                "overlap": [p for p in overlap[:3] if terms & tokens(p.text)],
                "idf": PassageIndex(passages).ranked(claim["claim"], 3),
            }
            for method, ranked in selected.items():
                indices = {int(p.source) for p in ranked}
                hits[method] |= any(r["sentences"] and set(r["sentences"]) <= indices for r in rationales)
        yield {"question_id": str(claim["id"]), **hits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tarfile.open(args.archive, "r:gz") as archive:
        def read(name):
            with archive.extractfile("data/" + name) as handle:
                return [json.loads(line) for line in handle if line.strip()]
        rows = list(evaluate(read("corpus.jsonl"), read("claims_dev.jsonl")))
    write_jsonl(args.output, rows)
    def outcomes(method):
        return [{"question_id": r["question_id"], "status": "answered", "correct": int(r[method])}
                for r in rows]
    print(json.dumps({"archive_sha256": file_digest(args.archive), "annotated_claims": len(rows),
                      "complete_rationale_hits_at_3": {k: sum(r[k] for r in rows) for k in ("idf", "overlap")},
                      "paired_difference": paired_yield_difference(outcomes("idf"), outcomes("overlap"))},
                     indent=2))


if __name__ == "__main__":
    main()
