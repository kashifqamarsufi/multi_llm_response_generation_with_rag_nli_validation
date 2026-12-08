import asyncio
from unittest.mock import Mock

from analysis.response_selector import ResponseSelector
from pipeline import Pipeline
from state.pipeline_state import PipelineState
from synthesis.consensus import Consensus
from synthesis.synthesizer import Synthesizer


def test_single_generator_is_flagged_before_proxy_scoring():
    p = Pipeline.__new__(Pipeline)
    p.selector, p.synthesizer = ResponseSelector(), Synthesizer()
    p.decision_engine = Mock()
    p.use_decision_engine = True
    async def generate(state):
        state.raw_responses = {"mistral": ["Paris.", "Paris."]}
        return state
    p.generate_responses = generate
    state, decision, _, _, _ = asyncio.run(p.execute_once(PipelineState(query="Where?"), "", {}))
    assert state.synthesized_response == "Paris."
    assert decision["action"] == "FLAG"
    assert decision["accept_probability"] is None
    assert decision["reason"] == "single_generator_no_consensus"
    p.decision_engine.decide.assert_not_called()


def test_consensus_requires_a_pair():
    c = Consensus()
    c.model = None
    assert c.evaluate({"only":"Paris."})["consensus_score"] is None
    assert c.evaluate({"a":"Paris.", "b":"Paris."})["consensus_score"] == 1
