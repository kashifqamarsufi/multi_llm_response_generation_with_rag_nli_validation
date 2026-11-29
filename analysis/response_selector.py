"""
Runs self-consistency for each LLM and selects the
best response from every model.

Input

{
    "tinyllama": [R1,R2,R3,R4],
    "mistral": [R1,R2,R3,R4],
    "phi3": [R1,R2,R3,R4]
}

Output

{
    "selected_responses": {...},
    "analysis": {...}
}
"""

from analysis.self_consistency import SelfConsistency


class ResponseSelector:

    def __init__(self):

        self.self_consistency = SelfConsistency()

    # --------------------------------------------------
    # Select Best Responses
    # --------------------------------------------------

    def select(
        self,
        model_responses: dict
    ) -> dict:

        selected = {}

        analysis = {}

        for model_name, responses in model_responses.items():

            result = self.self_consistency.evaluate(
                responses
            )

            selected[model_name] = result[
                "best_response"
            ]

            analysis[model_name] = result

        return {

            "selected_responses":
                selected,

            "analysis":
                analysis

        }