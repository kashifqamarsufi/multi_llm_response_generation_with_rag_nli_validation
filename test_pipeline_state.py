from state.pipeline_state import PipelineState


state = PipelineState()

state.query = "What is Artificial Intelligence?"

state.raw_responses = {
    "tinyllama": [
        "AI is ...",
        "Artificial Intelligence ...",
        "AI refers to ...",
        "AI is a branch ..."
    ]
}

state.selected_responses = {
    "tinyllama":
        "Artificial Intelligence is ..."
}

state.self_consistency_scores = {
    "tinyllama": 0.92
}

state.decision = "Accepted"

state.retry_count = 1

state.log("Pipeline initialized.")

state.log("Generated 4 responses.")

state.finish()

print()

print(state.summary())

print()

print("Logs")

for log in state.logs:
    print(log)