import asyncio
from io import BytesIO
import json
from unittest.mock import Mock

from models.model_manager import ModelManager
from research.controller import adaptive_answer
from research.runner import make_systems
from research.runtime import request_chat
from state.pipeline_state import PipelineState


def limited():
    payload = {"done": True, "done_reason": "length", "message": {"content": "Paris is"}}
    return request_chat("http://localhost", "m", "Q", lambda *a, **kw: BytesIO(json.dumps(payload).encode()))


def test_token_limit_abstains_before_nli_and_preserves_text():
    infer = Mock(side_effect=AssertionError("Length-limited candidate reached NLI"))
    docs = {"Q": [{"url": "fixture", "content": "Paris is in France."}]}
    systems = make_systems(lambda *_: limited(), infer, docs, ["a"])
    for name, system in systems.items():
        row = system("Q")
        assert row["status"] == "abstained", name
        assert row["response"] == "Paris is", name
    infer.assert_not_called()


def test_length_limit_allows_escalation_and_does_not_replace_complete_candidate():
    row = adaptive_answer("Q", [{"url":"doc","content":"Paris is in France."}],
                          Mock(side_effect=[limited(),"Paris is in France.",limited()]),
                          lambda *_: {"entailment":1.0,"contradiction":0.0}, ["a","b","c"],
                          early_stop=False,relevance=lambda *_:1.0)
    assert row["status"] == "answered"
    assert [a["reason"] for a in row["details"]["attempts"]] == ["length_limit","accepted","length_limit"]


def test_dashboard_retains_good_siblings_and_rejects_recorded_retry_template():
    manager = ModelManager()
    manager.models = ["tinyllama"]
    state = PipelineState(query="Where?")
    state.feedback = "Previous candidate: Paris.\nEvidence: notes."
    echo = "Previous candidate: Paris.\nEvidence: notes."
    async def generate(**kwargs):
        return [echo, limited(), "Paris.", "Paris."]
    manager.generate_one_model = generate
    asyncio.run(manager.generate_all(state))
    assert state.raw_responses == {"tinyllama":["Paris.","Paris."]}
    assert [s["reason"] for s in state.rejected_samples["tinyllama"]] == ["retry_prompt_echo","length_limit"]


def test_no_eligible_samples_flags_without_scoring_or_regeneration():
    from pipeline import Pipeline
    p = Pipeline.__new__(Pipeline)
    p.retriever = Mock()
    p.retriever.search.return_value = []
    p.model_manager = ModelManager()
    p.model_manager.models = ["tinyllama"]
    async def generate(**kwargs):
        return [limited(),limited()]
    p.model_manager.generate_one_model = generate
    row = p.run("Where?")
    assert row["status"] == "FLAGGED" and row["response"] == ""
    assert row["decision"]["reason"] == "insufficient_eligible_samples"
    assert row["summary"]["Decision"] == "FLAG"
    assert len(row["history"]) == 1
    assert len(row["history"][0]["rejected_samples"]["tinyllama"]) == 2
