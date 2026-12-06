"""Run inference against frozen questions and evidence, then score separate labels."""
import argparse
import csv
import hashlib
import json
import random
import os
import time
from pathlib import Path

from models.generation import candidate_issue
from research.benchmark import collect, held_out, join_labels, write_jsonl, key
from research.controller import adaptive_answer, evidence_prompt
from research.metrics import summarize
from research.statistics import paired_yield_difference
from research.runtime import model_inventory, request_chat, run_manifest

MODELS = ("tinyllama", "mistral", "phi3")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def make_systems(generate, infer, documents, models=MODELS):
    if len(models) not in (1, 3) or len(set(models)) != len(models):
        raise ValueError("Use one pilot model or three distinct comparison models")
    def direct(model, prompt):
        text = generate(model, prompt)
        issue = candidate_issue(text)
        return {"response": text, "status": "abstained" if issue else "answered",
                "details": {"model_calls": 1, **({"reason": issue} if issue else {})}}

    systems = {model: (lambda q, m=model: direct(m, q)) for model in models}
    systems["single_rag"] = lambda q: direct(models[0], evidence_prompt(q, documents[q]))
    systems["single_verified"] = lambda q: adaptive_answer(q, documents[q], generate, infer, models[:1])
    if len(models) == 1:
        return systems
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


def annotation_id(row, reference):
    payload = [row["question_id"], row["system"], row["question"], row["response"], reference]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()


def annotation_rows(rows, questions, seed=42):
    manifest = {q["question_id"]: q for q in questions}
    if len(manifest) != len(questions):
        raise ValueError("Duplicate question ID in annotation manifest")
    result = []
    for row in rows:
        question = manifest.get(row["question_id"])
        if question is None or question["question"] != row["question"]:
            raise ValueError("Recorded question differs from the manifest")
        if row["status"] == "error":
            continue
        reference = question.get("best_answer", "")
        blind_id = annotation_id(row, reference)
        result.append({"annotation_id": blind_id, "question": row["question"],
                       "response": row["response"], "reference": reference,
                       "correct": None})
    random.Random(seed).shuffle(result)
    return result


def score_rows(rows, annotations, questions, expected_systems=None, compare=False):
    expected = annotation_rows(rows, questions)
    displayed = {a["annotation_id"]: a for a in expected}
    labels = {}
    for a in annotations:
        ident = a["annotation_id"]
        if ident in labels or type(a["correct"]) is not int or a["correct"] not in (0, 1):
            raise ValueError("Duplicate or incomplete binary annotation")
        original = displayed.get(ident)
        if original is None or any(a.get(field) != original[field] for field in ("question", "response", "reference")):
            raise ValueError("Annotation text differs from the blinded candidate")
        labels[ident] = a["correct"]
    if set(labels) != {a["annotation_id"] for a in expected}:
        raise ValueError("Annotations do not match the recorded candidates")
    mapped = []
    systems = sorted({r["system"] for r in rows})
    if not systems:
        raise ValueError("No recorded systems")
    if expected_systems is not None and set(systems) != set(expected_systems):
        raise ValueError("Recorded systems do not match the experimental protocol")
    ids = {q["question_id"] for q in questions}
    if len(rows) != len(ids) * len(systems) or {(r["question_id"], r["system"]) for r in rows} != {(q, s) for q in ids for s in systems}:
        raise ValueError("Incomplete or duplicate system/question results")
    references = {q["question_id"]: q.get("best_answer", "") for q in questions}
    for r in rows:
        if r["status"] != "error":
            ident = annotation_id(r, references[r["question_id"]])
            mapped.append({"question_id": r["question_id"], "system": r["system"], "correct": labels[ident]})
    scored = join_labels(rows, mapped)
    grouped = {name: [r for r in scored if r["system"] == name] for name in systems}
    report = {name: summarize(grouped[name]) for name in systems}
    if compare:
        comparisons = {}
        for candidate, baseline in [("single_verified", "single_rag"),
                                    ("adaptive_verified", "single_verified"),
                                    ("adaptive_verified", "fixed_budget_verified")]:
            if candidate in grouped and baseline in grouped:
                comparisons[f"{candidate}_vs_{baseline}"] = paired_yield_difference(
                    grouped[candidate], grouped[baseline])
        return {"systems": report, "paired_correct_answer_yield": comparisons}
    return report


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
        if command in {"run", "score"}:
            p.add_argument("--pilot", action="store_true", help="Compare TinyLlama direct, RAG and verified RAG")
        if command == "freeze":
            p.add_argument("--fallback-evidence", help="Existing frozen evidence for exact question matches after live providers fail")
        if command == "prepare":
            p.add_argument("--count", type=int, default=100)
        if command == "run":
            p.add_argument("--manifest", required=True)
            p.add_argument("--cpu", action="store_true")
            p.add_argument("--num-predict", type=int, default=256)
            p.add_argument("--calls", help="Optional fresh JSONL path for individual call timings")
    args = parser.parse_args()
    if args.command == "prepare":
        sample = held_out(read_csv(args.source), [r["question"] for r in read_csv(args.development)], args.count)
        write_jsonl(args.output, sample)
    elif args.command == "freeze":
        from retrieval.duckduckgo_retriever import DuckDuckGoRetriever
        cached = evidence_map(read_jsonl(args.fallback_evidence)) if args.fallback_evidence else {}
        retriever = DuckDuckGoRetriever()
        write_jsonl(args.output, (retriever.snapshot(r["question"], cached=cached)
                                  for r in read_jsonl(args.questions)))
    elif args.command == "run":
        questions = read_jsonl(args.questions)
        documents = evidence_map(read_jsonl(args.evidence))
        validate_manifest(questions, documents, read_csv(args.development))
        from validation.nli_validation import NLIValidator
        if any(Path(p).exists() for p in (args.output, args.manifest, args.calls) if p):
            raise FileExistsError("Use new output and manifest paths")
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        models = MODELS[:1] if args.pilot else MODELS
        inventory = model_inventory(base_url, models, allow_missing=True)
        nli = NLIValidator()
        if not nli.available:
            raise RuntimeError("NLI dependencies unavailable")
        if args.num_predict < 1:
            raise ValueError("Generation budget must be positive")
        calls = Path(args.calls) if args.calls else None
        if calls:
            calls.touch(exist_ok=False)
        def generate(model, prompt):
            record = {"model": model, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
            start = time.perf_counter()
            try:
                if model in inventory["missing"]:
                    raise RuntimeError(f"Model unavailable: {model}")
                return request_chat(base_url, inventory["models"][model]["tag"], prompt,
                                    cpu_only=args.cpu, num_predict=args.num_predict, telemetry=record)
            except Exception as exc:
                record.update(error_type=type(exc).__name__, error=str(exc))
                raise
            finally:
                if calls:
                    record["wall_seconds"] = time.perf_counter() - start
                    with calls.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record, allow_nan=False) + "\n")
        systems = make_systems(generate, nli.validate, documents, models)
        manifest = run_manifest({"questions": args.questions, "evidence": args.evidence,
                                 "development": args.development}, inventory, nli.model_name, systems)
        from research.relevance import MODEL, REVISION, SPAN_MODEL, SPAN_REVISION, THRESHOLD
        manifest.update(num_predict=args.num_predict, cpu_only_requested=args.cpu)
        manifest["relevance"] = {"model": MODEL, "revision": REVISION, "span_model": SPAN_MODEL, "span_revision": SPAN_REVISION, "threshold": THRESHOLD}
        with Path(args.manifest).open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, allow_nan=False)
        write_jsonl(args.output, collect(questions, systems))
    elif args.command == "annotate":
        write_jsonl(args.output, annotation_rows(read_jsonl(args.results), read_jsonl(args.questions)))
    else:
        expected = (MODELS[0], "single_rag", "single_verified") if args.pilot else (
            *MODELS, "single_rag", "single_verified", "adaptive_verified", "fixed_budget_verified")
        report = score_rows(read_jsonl(args.results), read_jsonl(args.annotations), read_jsonl(args.questions),
                            expected_systems=expected, compare=True)
        with Path(args.output).open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
