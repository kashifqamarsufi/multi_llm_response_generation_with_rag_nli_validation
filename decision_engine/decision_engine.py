"""
Decision Engine

Uses the trained XGBoost model to decide
whether a generated response should be

1. Accepted
2. Regenerated
3. Flagged

This is the central controller between
Feature Engineering and the LLM pipeline.
"""

from decision_engine.xcb_predictor import XGBoostPredictor


class DecisionEngine:

    def __init__(

        self,

        max_attempts=3,

        model_name="xgboost_grouped.pkl"

    ):

        self.predictor = XGBoostPredictor(

            model_name=model_name

        )

        self.max_attempts = max_attempts

    # --------------------------------------------------

    def decide(

        self,

        feature_vector,

        attempt

    ):

        prediction = self.predictor.predict(

            feature_vector

        )

        accepted = (

            prediction["prediction"] == 1

        )

        if accepted:

            action = "ACCEPT"

        else:

            if attempt < self.max_attempts:

                action = "REGENERATE"

            else:

                action = "FLAG"

        return {

            "action": action,

            "accepted": accepted,

            "attempt": attempt,

            "max_attempts": self.max_attempts,

            "accept_probability":

                prediction["accept_probability"],

            "reject_probability":

                prediction["reject_probability"],

            "prediction":

                prediction["prediction"]

        }

    # --------------------------------------------------

    def should_continue(

        self,

        decision

    ):

        return (

            decision["action"]

            ==

            "REGENERATE"

        )

    # --------------------------------------------------

    def should_flag(

        self,

        decision

    ):

        return (

            decision["action"]

            ==

            "FLAG"

        )

    # --------------------------------------------------

    def should_accept(

        self,

        decision

    ):

        return (

            decision["action"]

            ==

            "ACCEPT"

        )