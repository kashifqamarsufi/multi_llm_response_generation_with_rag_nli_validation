"""
Feedback Generator

Generates feedback for the next generation attempt
when the current response is rejected.

The generated feedback is appended to the next prompt.
"""


class FeedbackGenerator:

    def __init__(self):

        pass

    # -----------------------------------------------------

    def generate(

        self,

        consensus_score,

        nli_scores,

        retrieval_confidence,

        self_consistency_scores

    ):

        feedback = []

        # --------------------------------------------
        # Consensus
        # --------------------------------------------

        if consensus_score < 0.75:

            feedback.append(

                "- The responses from different models have low semantic agreement. Focus on producing a more consistent answer."

            )

        # --------------------------------------------
        # NLI
        # --------------------------------------------

        if nli_scores["contradiction"] > 0.30:

            feedback.append(

                "- Your response contradicts the retrieved evidence. Remove unsupported or conflicting statements."

            )

        if nli_scores["neutral"] > 0.50:

            feedback.append(

                "- The retrieved evidence does not sufficiently support your response. Include more factual information."

            )

        if nli_scores["entailment"] < 0.70:

            feedback.append(

                "- Increase factual accuracy so the answer is better supported by the retrieved evidence."

            )

        # --------------------------------------------
        # Retrieval
        # --------------------------------------------

        if retrieval_confidence < 0.70:

            feedback.append(

                "- The available evidence has low confidence. Avoid making uncertain claims."

            )

        # --------------------------------------------
        # Self Consistency
        # --------------------------------------------

        for model, score in self_consistency_scores.items():

            if score < 0.70:

                feedback.append(

                    f"- The {model} responses were inconsistent. Produce a more stable and focused answer."

                )

        # --------------------------------------------
        # Default
        # --------------------------------------------

        if len(feedback) == 0:

            feedback.append(

                "- Improve clarity, factual accuracy and completeness while avoiding repetition."

            )

        # --------------------------------------------

        feedback_text = "\n".join(feedback)

        return {

            "feedback_list": feedback,

            "feedback_text": feedback_text

        }