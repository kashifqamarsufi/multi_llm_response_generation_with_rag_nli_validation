"""Independent arithmetic and split audit of a completed stance study."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile


def audit(archive, previous, out):
    with tarfile.open(archive) as tar:
        def read(split):
            return {r["id"]: r for r in map(json.loads, tar.extractfile("data/claims_" + split + ".jsonl"))}
        train, dev = read("train"), read("dev")
    old = json.loads(previous.read_bytes())
    lock = json.loads((out / "partition.json").read_bytes())
    assert lock["archive"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert lock["previous"] == hashlib.sha256(previous.read_bytes()).hexdigest()
    def docs(row):
        return set(row["evidence"]) | set(map(str, row["cited_doc_ids"]))
    used = set().union(*(docs(r) for r in dev.values()))
    for i in old["calibration"] + old["holdout"]:
        used.update(docs(train[i]))
    for part, ids in lock["partitions"].items():
        rows = list(map(json.loads, (out / (part + ".jsonl")).read_bytes().splitlines()))
        assert [r["id"] for r in rows] == ids
        for i, r in zip(ids, rows):
            claim = train[i]
            assert not (used & docs(claim))
            used.update(docs(claim))
            assert {a["label"] for a in claim["evidence"][r["document"]]} == {r["label"]}
    rows = list(map(json.loads, (out / "test.jsonl").read_bytes().splitlines()))
    report = json.loads((out / "report.json").read_bytes())
    predictions = json.loads((out / "predictions.json").read_bytes())
    assert set(predictions) == {str(r["id"]) for r in rows}
    for method, summary in report["stance"].items():
        decisions = [(predictions[str(r["id"])][method], int(r["label"] == "SUPPORT")) for r in rows]
        assert sum(p == y for p,y in decisions) == summary["correct"]
        assert sum(p >= 0 for p,_ in decisions) == summary["answered"]
        if "brier" in summary:
            loss = sum((predictions[str(r["id"])][method + "_p"] - int(r["label"]=="SUPPORT"))**2 for r in rows) / len(rows)
            assert abs(summary["brier"] - loss) < 1e-6
    gaps = Counter()
    for r in rows:
        label = r["label"]
        rationales = train[r["id"]]["evidence"][r["document"]]
        hit = any(set(x["sentences"]).issubset(r["ranked_sentences"]) for x in rationales if x["sentences"])
        decision = predictions[str(r["id"])]["sentence_gate"]
        outcome = "correct" if decision == int(label == "SUPPORT") else "miss"
        gaps[f"{label}/rationale_{'hit' if hit else 'miss'}/{outcome}"] += 1
    for method, hits in report["known_source_hits"].items():
        for k,n in hits.items():
            assert n == sum(bool(set(r["retrieved"][method][:int(k)]) & set(train[r["id"]]["evidence"])) for r in rows)
    return {"all_split_ids_and_document_stances_checked": sum(map(len,lock["partitions"].values())),
            "heldout_prediction_rows": len(rows), "methods_checked": len(report["stance"]),
            "sentence_gate_errors_by_complete_rationale_at_3": dict(sorted(gaps.items()))}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive","previous","out"):
        p.add_argument(arg,type=Path)
    print(json.dumps(audit(**vars(p.parse_args())), indent=2))
