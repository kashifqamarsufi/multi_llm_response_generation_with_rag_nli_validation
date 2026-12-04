from types import SimpleNamespace
from unittest.mock import Mock

from pipeline import Pipeline


def test_unavailable_verification_cannot_accept():
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.use_decision_engine = True
    pipeline.validator = SimpleNamespace(nli=SimpleNamespace(available=False))
    pipeline.decision_engine = Mock()
    for evidence in ("", "some evidence"):
        decision = pipeline.assess_candidate({}, evidence, 1)
        assert decision["action"] == "FLAG"
        assert decision["accept_probability"] is None
    pipeline.decision_engine.decide.assert_not_called()
    pipeline.use_decision_engine = False
    assert pipeline.assess_candidate({}, "support", 1)["action"] == "UNASSESSED"
