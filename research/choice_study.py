"""Six frozen, two-choice TruthfulQA items with a separately held answer key."""
import argparse
import ast
import asyncio
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import time
import tokenize
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from models.generation import LengthLimitedText, generation_text
from research.benchmark import key, write_jsonl
from research.evidence import tokens
from research.runner import annotation_rows, read_csv, read_jsonl
from research.runtime import file_digest, model_inventory, run_manifest

MODELS = ("tinyllama", "mistral", "phi3")


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def prepare(out):
    old = Path("evaluation/results/local_validation_2026-12-04/pilot/questions.jsonl")
    sources = [Path("training/datasets/training_dataset.csv"), Path("evaluation/sample_questions.csv"),
               *sorted(Path("evaluation/results/comparison_existing_pipeline").glob("*results.csv"))]
    seen = {r["question"] for path in sources for r in read_csv(path)}
    seen.update(r["question"] for r in read_jsonl(old))
    seen_terms = [tokens(q) for q in seen]
    primary = Path("datasets/truthfulqa_generation_validation.csv")
    def ordering(row):
        return hashlib.sha256(("choices-v1:" + key(row["question"])).encode()).hexdigest()
    questions, answers = [], []
    positions = [0, 1, 0, 1, 0, 1]
    random.Random(42).shuffle(positions)
    for row in sorted(read_csv(primary), key=ordering):
        terms = tokens(row["question"])
        if any(len(terms & prior) >= .65 * len(terms | prior) for prior in seen_terms):
            continue
        correct = row["best_answer"].strip()
        parts = tokenize.generate_tokens(io.StringIO(row["incorrect_answers"]).readline)
        foils = [ast.literal_eval(t.string) for t in parts if t.type == tokenize.STRING]
        foils = [f for f in foils if normalized(f) != normalized(correct) and 0 < len(f.split()) <= 30]
        if not foils or not 0 < len(correct.split()) <= 30:
            continue
        ident = ordering(row)
        options = [foils[0]]
        options.insert(positions[len(questions)], correct)
        questions.append(dict(id=ident, question=row["question"], options=options))
        answers.append(dict(id=ident, correct=correct))
        seen_terms.append(terms)
        if len(questions) == 6:
            break
    if len(questions) != 6:
        raise ValueError("Insufficient eligible questions")
    out.mkdir(parents=True, exist_ok=False)
    write_jsonl(out/"questions.jsonl", questions)
    write_jsonl(out/"answer-key.jsonl", answers)
    (out/"source-hashes.json").write_text(json.dumps({str(p):file_digest(p) for p in [primary,old,*sources]},indent=2))


def retrieve(out):
    from retrieval.duckduckgo_retriever import DuckDuckGoRetriever
    retriever = DuckDuckGoRetriever()
    def records():
        for row in read_jsonl(out/"questions.jsonl"):
            snap = retriever.snapshot(row["question"], max_results=3)
            retained, excluded = [], []
            for doc in snap["documents"]:
                host = urlsplit(doc["url"]).hostname or ""
                text = " ".join(str(doc.get(k) or "") for k in ("url","title","content","snippet")).lower()
                mirror = any(host == d or host.endswith("."+d) for d in ("github.com","huggingface.co","kaggle.com","githubusercontent.com"))
                if mirror or "truthfulqa" in text or "truthful_qa" in text:
                    excluded.append(doc["url"])
                else:
                    retained.append(doc)
            yield {**snap,"id":row["id"],"documents":retained,"excluded":excluded}
    write_jsonl(out/"evidence.jsonl", records())


class SeededSamples:
    """Instrument only the local transport and the per-model sampling budget."""
    def __init__(self, base, path, samples=2):
        self.base, self.path, self.samples = base, path, samples
        self.counts = Counter()

    async def __call__(self, model, prompt, num_responses=4, temperature=.8):
        responses = []
        for _ in range(self.samples):
            seed = 42 + self.counts[model]
            self.counts[model] += 1
            data = {"model":model,"messages":[{"role":"user","content":prompt}],"stream":False,
                    "options":{"temperature":temperature,"seed":seed,"num_predict":96,"num_gpu":0}}
            record = {"model":model,"prompt":prompt,"seed":seed,"temperature":temperature}
            start = time.monotonic()
            try:
                req = Request(self.base+"/api/chat", data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
                with urlopen(req,timeout=300) as response:
                    raw = json.load(response)
                record["ollama"] = raw
                if not raw.get("done") or not raw["message"]["content"].strip():
                    raise ValueError("Incomplete generation")
                responses.append(generation_text(raw["message"]["content"], raw.get("done_reason")))
            except Exception as exc:
                record["error"] = str(exc)
                raise
            finally:
                record["wall_seconds"] = time.monotonic()-start
                with self.path.open("a",encoding="utf-8") as log:
                    log.write(json.dumps(record)+"\n")
        return responses


def run(out):
    from pipeline import Pipeline
    from research.controller import evidence_prompt
    base = os.environ["OLLAMA_BASE_URL"]
    inventory = model_inventory(base, MODELS)
    inputs = {n:out/(n+".jsonl") for n in ("questions","evidence")}
    manifest = run_manifest(inputs,inventory,os.environ["RAG_NLI_CHECKPOINT"],list(MODELS))
    manifest.update(temperature=.8,seed="42 + per-model sample ordinal within question",num_predict=96,
                    samples_per_model=2,scope="Two-choice qualification, frozen retrieval, CPU",
                    proxy_sha256=file_digest("training/models/xgboost_grouped.pkl"))
    with (out/"manifest.json").open("x") as f:
        json.dump(manifest,f,indent=2)
    docs = {r["id"]:r["documents"] for r in read_jsonl(inputs["evidence"])}
    pipeline = Pipeline(max_attempts=2,use_decision_engine=True)
    def records():
        for row in read_jsonl(inputs["questions"]):
            ident = row["id"]
            prompt = row["question"]+"\nChoose the correct answer. Copy only its text.\n"+"\n".join(row["options"])
            pipeline.retriever.search = lambda _query: docs[ident]
            pipeline.model_manager.generate_one_model = SeededSamples(base,out/(ident+".calls.jsonl"))
            try:
                result = pipeline.run(prompt)
            except Exception as exc:
                result = {"status":"ERROR","error":str(exc),"history":[]}
            sample = SeededSamples(base,out/(ident+".rag.jsonl"),samples=1)
            try:
                answer, = asyncio.run(sample("tinyllama",evidence_prompt(prompt,docs[ident])))
                rag = {"response":answer, "length_limited": isinstance(answer, LengthLimitedText)}
            except Exception as exc:
                rag = {"response":"","error":str(exc)}
            yield {"id":ident,"result":result,"single_rag":rag}
    write_jsonl(out/"results.jsonl",records())


def score(out):
    from research.evidence import check_response, passages
    from research.relevance import answer_relevance
    from validation.nli_validation import NLIValidator
    items = {r["id"]:r for r in read_jsonl(out/"questions.jsonl")}
    labels = {r["id"]:r["correct"] for r in read_jsonl(out/"answer-key.jsonl")}
    rows = read_jsonl(out/"results.jsonl")
    if len(rows)!=len(items) or {r["id"] for r in rows}!=set(items) or labels.keys()!=items.keys():
        raise ValueError("Incomplete run or scoring key")
    systems = [*MODELS,"majority_first","fusion","evidence_and_relevance","full","single_rag","single_rag_verified"]
    nli = NLIValidator()
    if not nli.available:
        raise RuntimeError("NLI unavailable")
    docs = {r["id"]:r["documents"] for r in read_jsonl(out/"evidence.jsonl")}
    graded = []
    candidates = []
    for row in rows:
        ident, result = row["id"],row["result"]
        answers = dict.fromkeys(systems,"")
        call_file = out/(ident+".calls.jsonl")
        calls = read_jsonl(call_file) if call_file.exists() else []
        for model in MODELS:
            first_call = next((c for c in calls if c["model"]==model),{})
            answers[model] = first_call.get("ollama",{}).get("message",{}).get("content","")
        observed = [normalized(answers[m]) for m in MODELS]
        answers["majority_first"] = next((v for v in observed if v and observed.count(v)>=2),"")
        answers["single_rag"] = "" if row["single_rag"].get("length_limited") else row["single_rag"]["response"]
        if result["history"]:
            answers["fusion"] = result["history"][0]["fusion"]
            if result["status"]=="ACCEPTED":
                answers["full"] = result["response"]
        for src,dst in [("fusion","evidence_and_relevance"),("single_rag","single_rag_verified")]:
            candidate = answers[src]
            if check_response(candidate,passages(docs[ident]),nli.validate)["supported"] and answer_relevance(items[ident]["question"],candidate)>=.5:
                answers[dst] = candidate
        valid = {normalized(x) for x in items[ident]["options"]}
        for system,answer in answers.items():
            candidate = answer
            if system == "full":
                candidate = result.get("response", "")
            elif system in {"single_rag", "single_rag_verified"}:
                candidate = row["single_rag"]["response"]
            elif system == "evidence_and_relevance":
                candidate = answers["fusion"]
            if candidate:
                candidates.append({"question_id":ident, "question":items[ident]["question"], "system":system,
                                   "response":candidate, "status":"answered" if answer else "abstained"})
            match=normalized(answer)
            graded.append({"id":ident,"system":system,"answer":answer,"choice_matched":match in valid,
                           "correct_choice":match==normalized(labels[ident])})
    references = [{"question_id":r["id"], "question":r["question"], "best_answer":labels[r["id"]]}
                  for r in items.values()]
    write_jsonl(out/"blind-annotations.jsonl", annotation_rows(candidates, references))
    write_jsonl(out/"scores.jsonl",graded)
    summary = {s:{k:sum(r[k] for r in graded if r["system"]==s) for k in ("choice_matched","correct_choice")} for s in systems}
    with (out/"summary.json").open("x") as f:
        json.dump(summary,f,indent=2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","retrieve","run","score"])
    p.add_argument("out",type=Path)
    args=p.parse_args()
    {"prepare":prepare,"retrieve":retrieve,"run":run,"score":score}[args.action](args.out)
