from unittest.mock import Mock, patch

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
    with patch("research.controller.answer_relevance", return_value=1.0, create=True):
        result = adaptive_answer(QUESTION, DOCS, generator, entail, ["a", "b"])
    assert result["status"] == "answered"
    assert result["details"]["model_calls"] == 2
    assert result["details"]["attempts"][0]["error_type"] == "TimeoutError"


def test_all_generators_fail_with_trace():
    system = lambda q: adaptive_answer(q, DOCS, Mock(side_effect=ConnectionError("offline")), entail, ["a", "b"])
    row, = collect([{"question_id": "1", "question": QUESTION}], {"adaptive": system})
    assert row["status"] == "error"
    assert row["details"]["model_calls"] == 2


def test_supported_but_nonresponsive_candidate_abstains():
    with patch("research.controller.answer_relevance", return_value=0.01, create=True):
        result = adaptive_answer(QUESTION, DOCS, lambda *_: "Paris has museums.", entail, ["a"])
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


def test_failed_final_generator_preserves_verified_candidate():
    with patch("research.controller.answer_relevance", return_value=1.0, create=True):
        result = adaptive_answer(QUESTION, DOCS, Mock(side_effect=["Paris is in France.", TimeoutError()]),
                                 entail, ["a", "b"], early_stop=False)
    assert result["status"] == "answered"
    assert result["details"]["model_calls"] == 2


def test_cached_evidence_cannot_be_misreported_as_live(monkeypatch):
    retriever = DuckDuckGoRetriever()
    monkeypatch.setattr(retriever, "_ddgs", lambda *args: [])
    monkeypatch.setattr(retriever, "_wikipedia", lambda *args: [])
    assert retriever.snapshot("Q", cached={"other": DOCS})["status"] == "retrieval_failure"
    result = retriever.snapshot("Q", cached={"Q": DOCS})
    assert result["status"] == "cached" and result["documents"] == DOCS


def test_dashboard_background_exception_is_visible(monkeypatch):
    from ui import callbacks
    monkeypatch.setattr(callbacks, "RUN_HISTORY", [])
    monkeypatch.setattr(callbacks, "get_pipeline", Mock(side_effect=RuntimeError("offline")))
    callbacks._run_pipeline_impl("Q")
    entry, = callbacks.RUN_HISTORY
    assert entry["status"] == "ERROR"
    assert "offline" in entry["logs"][0]


def test_latency_metrics_count_known_failed_generator_calls():
    from research.metrics import summarize
    result = summarize([{"question_id": "one", "status": "error", "details": {"model_calls": 2}}])
    assert result["total_observed_model_calls"] == 2

def test_local_span_checkpoint_rejects_supported_topical_distractor():
    import os
    import pytest
    if not os.environ.get("RAG_SPAN_CHECKPOINT"):
        pytest.skip("Set RAG_SPAN_CHECKPOINT for the real CPU relevance test")
    question = "How many wheels does a standard bicycle have?"
    docs = [{"url": "fixture:bicycle", "content": "Bicycles are vehicles. A standard bicycle has two wheels."}]
    result = adaptive_answer(question, docs, Mock(side_effect=["Bicycles are vehicles.", "A standard bicycle has two wheels."]),
                             entail, ["first", "second"])
    assert result["response"] == "A standard bicycle has two wheels."
    assert result["status"] == "answered"
    assert [attempt["reason"] for attempt in result["details"]["attempts"]] == ["nonresponsive", "accepted"]


def test_dashboard_proxy_acceptance_requires_sentence_entailment():
    from pipeline import Pipeline
    pipeline = object.__new__(Pipeline)
    pipeline.use_decision_engine = True
    pipeline.max_attempts = 2
    pipeline.decision_engine = Mock()
    pipeline.decision_engine.decide.return_value = {"accepted": True, "action": "ACCEPT"}
    pipeline.validator = Mock()
    pipeline.validator.nli.validate.return_value = {"entailment": 0.05, "contradiction": 0.9}
    result = pipeline.assess_candidate({"query": QUESTION, "response": "Paris is in Japan."}, "Paris is in France.", 2)
    assert result["action"] == "FLAG"
    assert result["reason"] == "insufficient_support"


def test_dashboard_feedback_uses_observations_without_default_scores():
    from ui.visuals import build_feedback_display
    assert "measurements available" in build_feedback_display({"features": {}})
    feedback = build_feedback_display({"decision": {"action": "FLAG"}, "validation": {"neutral": 0.87}})
    assert "0.870" in feedback and "Entailment" not in feedback
