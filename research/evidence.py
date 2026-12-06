"""Sentence-level evidence checks; support is not a guarantee of truth."""
import re
import math
from collections import Counter
from dataclasses import dataclass, asdict


def tokens(text):
    return set(re.findall(r"\w+", text.casefold()))


def sentences(text):
    claims = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        sentence = sentence.strip()
        if not sentence:
            continue
        parts = [part.strip() for part in sentence.split(";")]
        # Split only explicit named subjects with their own finite verb. Keep
        # quotation, attribution and conditional scope inside one hypothesis.
        scoped = re.search(r"""["“”]|\b(if|unless|or|that|according|said|claims|would|could|may|might)\b""",
                           sentence, re.IGNORECASE)
        independent = len(parts) > 1 and not scoped and all(
            re.match(r"^[A-Z][\w-]*(?:\s+[A-Z][\w-]*)*\s+(?:is|are|has|have)\s+\S", p)
            for p in parts)
        claims.extend(parts if independent else [sentence])
    return claims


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


class PassageIndex:
    """Rank unique passages by the inverse document frequency of matching terms."""

    def __init__(self, evidence):
        self.entries = []
        counts = Counter()
        seen = set()
        for passage in evidence:
            normalized = " ".join(passage.text.casefold().split())
            if normalized in seen:
                continue
            seen.add(normalized)
            terms = tokens(passage.text)
            counts.update(terms)
            self.entries.append((passage, terms))
        self.weights = {t: math.log1p((len(self.entries) - n + 0.5) / (n + 0.5))
                        for t, n in counts.items()}

    def ranked(self, text, limit):
        query = sorted(tokens(text))
        scores = [(sum(self.weights[t] for t in query if t in terms), passage)
                  for passage, terms in self.entries]
        scores.sort(key=lambda item: item[0], reverse=True)
        return [passage for score, passage in scores[:limit] if score > 0]


def check_response(response, evidence, infer, top_k=3, threshold=0.8):
    """Use lexical passage ranking and an injected NLI model. Fail closed."""
    if top_k < 1 or not 0.5 <= threshold <= 1:
        raise ValueError("Invalid verifier configuration")
    index = evidence if isinstance(evidence, PassageIndex) else PassageIndex(evidence)
    checks = []
    for claim in sentences(response):
        scores = []
        for passage in index.ranked(claim, top_k):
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
