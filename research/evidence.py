"""Sentence-level evidence checks; support is not a guarantee of truth."""
import re
import math
from dataclasses import dataclass, asdict


def tokens(text):
    return set(re.findall(r"\w+", text.casefold()))


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


@dataclass(frozen=True)
class Passage:
    source: str
    text: str


def passages(documents, words=80):
    if words < 1:
        raise ValueError("words must be positive")
    result = []
    for doc in documents:
        source = str(doc.get("url") or "").strip()
        if not source:
            continue
        content = str(doc.get("content") or doc.get("snippet") or "")
        parts = content.split()
        for i in range(0, len(parts), words):
            result.append(Passage(source, " ".join(parts[i:i + words])))
    return result


def check_response(response, evidence, infer, top_k=3, threshold=0.8):
    """Use lexical passage ranking and an injected NLI model. Fail closed."""
    if top_k < 1 or not 0.5 <= threshold <= 1:
        raise ValueError("Invalid verifier configuration")
    checks = []
    for claim in sentences(response):
        query = tokens(claim)
        ranked = sorted(evidence, key=lambda p: len(query & tokens(p.text)), reverse=True)
        scores = []
        for passage in ranked[:top_k]:
            if not query & tokens(passage.text):
                continue
            score = infer(claim, passage.text)
            entailment = float(score["entailment"])
            contradiction = float(score["contradiction"])
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in (entailment, contradiction)):
                raise ValueError("Invalid NLI probabilities")
            if entailment + contradiction > 1.000001:
                raise ValueError("NLI probabilities exceed one")
            scores.append({**asdict(passage), "entailment": entailment,
                           "contradiction": contradiction})
        supported = any(s["entailment"] >= threshold for s in scores)
        contradicted = any(s["contradiction"] >= threshold for s in scores)
        label = "contradicted" if contradicted else "supported" if supported else "unverified"
        checks.append({"claim": claim, "label": label, "evidence": scores})
    return {"checks": checks, "supported": bool(checks) and all(c["label"] == "supported" for c in checks)}
