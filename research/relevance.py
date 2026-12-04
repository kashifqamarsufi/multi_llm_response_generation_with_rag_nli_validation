"""Independent question/answer compatibility score, with no reference or evidence input."""
from functools import lru_cache
import os
import re

MODEL = "iarfmoose/bert-base-cased-qa-evaluator"
REVISION = "edfb0e29d78453325a95d9a61d4d26d3598e402b"
THRESHOLD = 0.5


@lru_cache(maxsize=1)
def _load():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = os.environ.get("RAG_QA_CHECKPOINT", MODEL)
    tokenizer = AutoTokenizer.from_pretrained(path, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(path, revision=REVISION).eval()
    return tokenizer, model


def answer_relevance(question, answer):
    import torch
    def words(text):
        return re.findall(r"\w+", text.casefold())
    if not words(answer) or words(question) == words(answer):
        return 0.0
    tokenizer, model = _load()
    inputs = tokenizer(question, answer, return_tensors="pt", truncation=True, max_length=512)
    with torch.inference_mode():
        logits = model(**inputs).logits
        return float(logits.softmax(dim=-1)[0, 1])
