"""Regression using recorded dashboard input, with a fast injected verification fixture."""
from unittest.mock import Mock, patch

from pipeline import Pipeline


def test_verified_unanimity_flags_proxy_disagreement_without_accepting():
    p = object.__new__(Pipeline)
    p.use_decision_engine = True
    p.max_attempts = 2
    p.decision_engine = Mock()
    p.decision_engine.decide.side_effect = lambda *_: {"accepted": False, "action": "REGENERATE"}
    p.validator = Mock()
    p.validator.nli.validate.return_value = {"entailment": 0.99, "contradiction": 0.001}
    text = "The capital of France is Paris."
    features = {"query": "What is the capital of France?", "response": text}
    selected = dict.fromkeys(["a", "b", "c"], text)
    with patch("research.relevance.answer_relevance", return_value=1.0):
        decision = p.assess_candidate(features, text, 1, selected=selected)
        assert not decision["accepted"] and decision["action"] == "FLAG"
        selected["b"] = "London"
        assert p.assess_candidate(features, text, 1, selected=selected)["action"] == "REGENERATE"
