"""Metrics based on independent answer annotations, not model acceptance."""
from statistics import mean, median


def summarize(rows):
    rows = list(rows)
    if not rows:
        raise ValueError("No evaluation rows")
    if len({r["question_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate question IDs within system")
    valid = [r for r in rows if r["status"] != "error"]
    if any(r.get("correct") not in (0, 1) for r in valid):
        raise ValueError("Independent binary correctness labels required for every candidate")
    if any(r["status"] not in {"answered", "abstained", "error"} for r in rows):
        raise ValueError("Unknown outcome")
    answered = [r for r in valid if r["status"] == "answered"]
    tp = sum(r["correct"] == 1 for r in answered)
    fp = len(answered) - tp
    fn = sum(r["correct"] == 1 for r in valid if r["status"] == "abstained")
    tn = len(valid) - tp - fp - fn
    def ratio(a, b):
        return a / b if b else None
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    latency = [float(r["latency_ms"]) for r in valid if r.get("latency_ms") is not None]
    calls = [r.get("details", {}).get("model_calls") for r in valid]
    known_calls = [c for c in calls if type(c) is int and c >= 0]
    return {"n": len(rows),
            "model_call_observations": len(known_calls),
            "mean_model_calls": mean(known_calls) if known_calls else None,
            "total_observed_model_calls": sum(known_calls) if known_calls else None, "errors": len(rows) - len(valid),
            "coverage": ratio(len(answered), len(rows)),
            "correct_answer_rate": ratio(tp, len(rows)),
            "error_among_answered": ratio(fp, len(answered)),
            "candidate_correctness": ratio(tp + fn, len(valid)),
            "decision_accuracy": ratio(tp + tn, len(valid)),
            "accept_precision": precision, "accept_recall": recall,
            "accept_f1": ratio(2 * tp, 2 * tp + fp + fn),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "mean_latency_ms": mean(latency) if latency else None,
            "median_latency_ms": median(latency) if latency else None}
