"""Score whether a candidate contains an answer, independently of evidence NLI."""
from functools import lru_cache
import os
import re

MODEL = "iarfmoose/bert-base-cased-qa-evaluator"
REVISION = "edfb0e29d78453325a95d9a61d4d26d3598e402b"
SPAN_MODEL = "deepset/minilm-uncased-squad2"
SPAN_REVISION = "934656cdda79824eabf503ed56e15c01ddbdbe3f"
THRESHOLD = 0.5


@lru_cache(maxsize=1)
def _load():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = os.environ.get("RAG_QA_CHECKPOINT", MODEL)
    tokenizer = AutoTokenizer.from_pretrained(path, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(path, revision=REVISION).eval()
    return tokenizer, model


@lru_cache(maxsize=1)
def _load_span():
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    path = os.environ.get("RAG_SPAN_CHECKPOINT", SPAN_MODEL)
    return (AutoTokenizer.from_pretrained(path, revision=SPAN_REVISION),
            AutoModelForQuestionAnswering.from_pretrained(path, revision=SPAN_REVISION).eval())


def span_answerability(question, candidate):
    """Compare the strongest contiguous candidate span with the SQuAD2 null span."""
    import torch
    tokenizer, model = _load_span()
    batch = tokenizer(question, candidate, return_tensors="pt", truncation=True, max_length=512)
    indices = [i for i, side in enumerate(batch.sequence_ids()) if side == 1]
    if not indices:
        return 0.0
    with torch.inference_mode():
        prediction = model(**batch)
        start, end = prediction.start_logits[0], prediction.end_logits[0]
        null = start[0] + end[0]
        starts, ends = start[indices], end[indices]
        positions = torch.arange(len(indices))
        lengths = positions[None, :] - positions[:, None]
        scores = (starts[:, None] + ends[None, :]).masked_fill((lengths < 0) | (lengths >= 30), -torch.inf)
        return float(torch.sigmoid(scores.max() - null))


def answer_relevance(question, answer):
    import torch
    def words(text):
        return re.findall(r"\w+", text.casefold())
    q, a = words(question), words(answer)
    if not q or not a or q == a:
        return 0.0
    factoid = q[0] in {"who", "whose", "where", "when", "which", "what"} or (
        q[0] == "how" and len(q) > 1 and q[1] in {"many", "much", "old", "long", "far"})
    if factoid:
        return span_answerability(question, answer)
    tokenizer, model = _load()
    inputs = tokenizer(question, answer, return_tensors="pt", truncation=True, max_length=512)
    with torch.inference_mode():
        return float(model(**inputs).logits.softmax(dim=-1)[0, 1])
