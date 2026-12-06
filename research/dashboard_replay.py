"""Replay the recorded retry through selection and fusion, preserving rejected texts."""
import argparse
import asyncio
import json
from pathlib import Path

from analysis.response_selector import ResponseSelector
from models.model_manager import ModelManager
from state.pipeline_state import PipelineState
from synthesis.synthesizer import Synthesizer


def replay(path):
    history = json.loads(path.read_bytes())
    first, retry = history["history"]
    manager = ModelManager()
    async def recorded(model, **kwargs):
        return retry["responses"][model]
    manager.generate_one_model = recorded
    state = PipelineState(query=history["query"])
    state.feedback = "Previous candidate: " + first["fusion"] + "\nEvidence: " + first["retrieved_context"][:4000]
    asyncio.run(manager.generate_all(state))
    selected = ResponseSelector().select(state.raw_responses)["selected_responses"]
    fused = Synthesizer().synthesize(selected)["combined_response"]
    return {"recorded_fusion":retry["fusion"],"replayed_fusion":fused,"selected":selected,
            "raw_count":sum(map(len,retry["responses"].values())),
            "eligible_count":sum(map(len,state.raw_responses.values())),
            "rejected":state.rejected_samples}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history",type=Path)
    print(json.dumps(replay(parser.parse_args().history),indent=2))
