"""Paired CPU budget ablation on two prespecified historical pilot prompts."""
import argparse
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

from research.runner import read_jsonl
from research.runtime import file_digest, model_inventory
from research.benchmark import write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    models = ["tinyllama","mistral","phi3"]
    base = os.environ["OLLAMA_BASE_URL"]
    inventory = model_inventory(base,models)
    questions = read_jsonl(args.questions)[:2]
    def rows():
        for model in models:
            for i,q in enumerate(questions):
                for budget in ([48,160] if i==0 else [160,48]):
                    opts = dict(seed=42,temperature=0,num_gpu=0,num_predict=budget)
                    request = {"model":model,"messages":[{"role":"user","content":q["question"]}],
                               "stream":False,"options":opts}
                    record = {"question_id":q["question_id"],"request":request,"inventory":inventory,
                              "questions_sha256":file_digest(args.questions)}
                    start = time.monotonic()
                    try:
                        req = Request(base+"/api/chat",data=json.dumps(request).encode(),headers={"Content-Type":"application/json"})
                        with urlopen(req,timeout=360) as response:
                            record["raw"]=json.load(response)
                    except Exception as exc:
                        record["error"]=str(exc)
                    record["wall_seconds"]=time.monotonic()-start
                    yield record
    write_jsonl(args.out,rows())


if __name__=="__main__":
    main()
