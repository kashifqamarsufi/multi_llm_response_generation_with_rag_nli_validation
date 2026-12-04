from unittest.mock import Mock

from research.benchmark import collect
from research.controller import adaptive_answer
from research.runtime import model_inventory
from retrieval.duckduckgo_retriever import DuckDuckGoRetriever

DOCS = [{"url": "fixture:france", "content": "Paris is in France. Paris has museums."}]
QUESTION = "Which country is Paris in?"


def entail(*args):
    return {"entailment": 1.0, "contradiction": 0.0}


def test_timeout_recovers_and_counts_failed_attempt():
    generator = Mock(side_effect=[TimeoutError("timeout"), "Paris is in France."])
    result = adaptive_answer(QUESTION, DOCS, generator, entail, ["a", "b"], relevance=lambda *_: 1)
    assert result["status"] == "answered"
    assert result["details"]["model_calls"] == 2
    assert result["details"]["attempts"][0]["error_type"] == "TimeoutError"


def test_all_generators_fail_with_trace():
    system = lambda q: adaptive_answer(q, DOCS, Mock(side_effect=ConnectionError("offline")), entail, ["a", "b"])
    row, = collect([{"question_id": "1", "question": QUESTION}], {"adaptive": system})
    assert row["status"] == "error"
    assert row["details"]["model_calls"] == 2


def test_supported_but_nonresponsive_candidate_abstains():
    result = adaptive_answer(QUESTION, DOCS, lambda *_: "Paris has museums.", entail,
                             ["a"], relevance=lambda *_: 0.01)
    assert result["status"] == "abstained"
    assert result["details"]["attempts"][0]["reason"] == "nonresponsive"


def test_verifier_failure_is_distinct_from_missing_evidence():
    result = adaptive_answer(QUESTION, DOCS, lambda *_: "Paris is in France.",
                             Mock(side_effect=RuntimeError("unavailable")), ["a"])
    assert result["status"] == "error"
    assert result["details"]["attempts"][0]["reason"] == "verifier_error"


def test_inventory_records_missing_tag_without_disabling_other_arms():
    def fetch(url):
        return {"version": "v"} if url.endswith("version") else {"models": [{"name":"b:latest","digest":"d"}]}
    inventory = model_inventory("http://local", ["a","b"], fetch, allow_missing=True)
    assert inventory["missing"] == ["a"]
    assert inventory["models"]["b"]["digest"] == "d"


def test_retrieval_fallback_records_actual_provider(monkeypatch):
    retriever = DuckDuckGoRetriever()
    monkeypatch.setattr(retriever, "_ddgs", Mock(side_effect=TimeoutError()))
    monkeypatch.setattr(retriever, "_wikipedia", lambda *args: DOCS)
    result = retriever.snapshot(QUESTION)
    assert result["documents"] == DOCS
    assert result["provider"] == "wikipedia"
    assert result["attempts"][0]["status"] == "error"


def test_total_retrieval_failure_is_visible(monkeypatch):
    retriever = DuckDuckGoRetriever()
    monkeypatch.setattr(retriever, "_ddgs", lambda *args: [])
    monkeypatch.setattr(retriever, "_wikipedia", Mock(side_effect=TimeoutError()))
    result = retriever.snapshot(QUESTION)
    assert result["status"] == "retrieval_failure"
    assert result["documents"] == []


def test_calibration_partitions_exclude_shared_documents():
    from research.scifact_calibration import partition
    def row(i, doc):
        return {"id": i,"claim": str(i),"evidence": {str(doc): []},"cited_doc_ids":[doc]}
    cal, test = partition([row(i,i//2) for i in range(24)], [row(99,0)], size=3)
    docs = [next(iter(r["evidence"])) for r in cal + test]
    assert len(set(docs)) == 6 and "0" not in docs
