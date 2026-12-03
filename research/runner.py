"""Run inference against frozen questions and evidence, then score separate labels."""
import argparse
import asyncio
import csv
import hashlib
import json
import random
from pathlib import Path

from research.benchmark import collect, held_out, join_labels, write_jsonl, key
from research.controller import adaptive_answer, evidence_prompt
from research.metrics import summarize

MODELS = ("tinyllama", "mistral", "phi3")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def make_systems(generate, infer, documents, models=MODELS):
    if len(models) != 3 or len(set(models)) != 3:
        raise ValueError("Three distinct models are required for this comparison")
    def baseline(model):
        return lambda q: {"response": generate(model, q), "status": "answered",
                          "details": {"model_calls": 1}}

    def rag(q):
        return {"response": generate(models[0], evidence_prompt(q, documents[q])),
                "status": "answered", "details": {"model_calls": 1}}

    systems = {model: baseline(model) for model in models}
    systems["single_rag"] = rag
    systems["single_verified"] = lambda q: adaptive_answer(q, documents[q], generate, infer, models[:1])
    systems["adaptive_verified"] = lambda q: adaptive_answer(q, documents[q], generate, infer, models)
    systems["fixed_budget_verified"] = lambda q: adaptive_answer(q, documents[q], generate, infer, models, early_stop=False)
    return systems


def validate_manifest(questions, documents, development):
    used = {key(row["question"]) for row in development}
    seen, ids = set(), set()
    for row in questions:
        q = row["question"]
        normalized = key(q)
        ident = row["question_id"]
        if not normalized or normalized in used or normalized in seen or ident in ids:
            raise ValueError("Empty, duplicate or development question in evaluation manifest")
        if q not in documents or not isinstance(documents[q], list):
            raise ValueError("Missing frozen evidence for question")
        seen.add(normalized)
        ids.add(ident)
    if not seen or set(documents) != {row["question"] for row in questions}:
        raise ValueError("Evidence and question manifests must match exactly")


def evidence_map(rows):
    result = {}
    for row in rows:
        if row["question"] in result:
            raise ValueError("Duplicate evidence snapshot")
        result[row["question"]] = row["documents"]
    return result


def annotation_rows(rows, questions, seed=42):
    references = {q["question_id"]: q.get("best_answer", "") for q in questions}
    result = []
    for row in rows:
        if row["status"] == "error":
            continue
        ident = [row["question_id"], row["system"]]
        blind_id = hashlib.sha256(json.dumps(ident).encode()).hexdigest()
        result.append({"annotation_id": blind_id, "question": row["question"],
                       "response": row["response"], "reference": references[row["question_id"]],
                       "correct": None})
    random.Random(seed).shuffle(result)
    return result


def score_rows(rows, annotations, questions):
    expected = annotation_rows(rows, questions)
    labels = {}
    for a in annotations:
        ident = a["annotation_id"]
        if ident in labels or type(a["correct"]) is not int or a["correct"] not in (0, 1):
            raise ValueError("Duplicate or incomplete binary annotation")
        labels[ident] = a["correct"]
    if set(labels) != {a["annotation_id"] for a in expected}:
        raise ValueError("Annotations do not match the recorded candidates")
    mapped = []
    systems = sorted({r["system"] for r in rows})
    if not systems:
        raise ValueError("No recorded systems")
    ids = {q["question_id"] for q in questions}
    if len(rows) != len(ids) * len(systems) or {(r["question_id"], r["system"]) for r in rows} != {(q, s) for q in ids for s in systems}:
        raise ValueError("Incomplete or duplicate system/question results")
    for r in rows:
        if r["status"] != "error":
            ident = hashlib.sha256(json.dumps([r["question_id"], r["system"]]).encode()).hexdigest()
            mapped.append({"question_id": r["question_id"], "system": r["system"], "correct": labels[ident]})
    scored = join_labels(rows, mapped)
    return {name: summarize(r for r in scored if r["system"] == name) for name in systems}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command, names in [("prepare", ("source", "development", "output")),
                           ("freeze", ("questions", "output")),
                           ("run", ("questions", "evidence", "development", "output")),
                           ("annotate", ("results", "questions", "output")),
                           ("score", ("results", "questions", "annotations", "output"))]:
        p = sub.add_parser(command)
        for name in names:
            p.add_argument(f"--{name}", required=True)
        if command == "prepare":
            p.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    if args.command == "prepare":
        sample = held_out(read_csv(args.source), [r["question"] for r in read_csv(args.development)], args.count)
        write_jsonl(args.output, sample)
    elif args.command == "freeze":
        from retrieval.duckduckgo_retriever import DuckDuckGoRetriever, RETRIEVAL_AVAILABLE
        if not RETRIEVAL_AVAILABLE:
            raise RuntimeError("Retrieval dependencies unavailable")
        retriever = DuckDuckGoRetriever()
        write_jsonl(args.output, ({"question": r["question"], "documents": retriever.search(r["question"])}
                                  for r in read_jsonl(args.questions)))
    elif args.command == "run":
        questions = read_jsonl(args.questions)
        documents = evidence_map(read_jsonl(args.evidence))
        validate_manifest(questions, documents, read_csv(args.development))
        from models.ollama_client import OllamaClient
        from validation.nli_validation import NLIValidator
        nli = NLIValidator()
        if not nli.available:
            raise RuntimeError("NLI dependencies unavailable")
        def generate(model, prompt):
            async def request():
                return await OllamaClient().generate(model, prompt, temperature=0.0)
            return asyncio.run(request())
        write_jsonl(args.output, collect(questions, make_systems(generate, nli.validate, documents)))
    elif args.command == "annotate":
        write_jsonl(args.output, annotation_rows(read_jsonl(args.results), read_jsonl(args.questions)))
    else:
        report = score_rows(read_jsonl(args.results), read_jsonl(args.annotations), read_jsonl(args.questions))
        with Path(args.output).open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
