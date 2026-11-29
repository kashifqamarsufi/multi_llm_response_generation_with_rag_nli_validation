"""
Threshold Manager

Manages dynamic acceptance thresholds
for the XGBoost Decision Engine.

Initially uses a default threshold.
As more validation data becomes available,
the threshold can be updated automatically.
"""


class ThresholdManager:

    def __init__(

        self,

        initial_threshold=0.50

    ):

        self.threshold = initial_threshold

        self.history = []

    # --------------------------------------------------

    def get_threshold(self):

        return self.threshold

    # --------------------------------------------------

    def update_threshold(

        self,

        new_threshold

    ):

        new_threshold = max(

            0.0,

            min(

                1.0,

                float(new_threshold)

            )

        )

        self.threshold = new_threshold

    # --------------------------------------------------

    def record(

        self,

        probability,

        accepted

    ):

        self.history.append({

            "probability": float(probability),

            "accepted": bool(accepted)

        })

    # --------------------------------------------------

    def adaptive_update(self):

        """
        Automatically adjusts the threshold
        using historical accepted predictions.

        This can later be replaced with a
        more advanced strategy.
        """

        accepted_scores = [

            sample["probability"]

            for sample in self.history

            if sample["accepted"]

        ]

        if len(accepted_scores) == 0:

            return self.threshold

        self.threshold = (

            sum(accepted_scores)

            / len(accepted_scores)

        )

        return self.threshold

    # --------------------------------------------------

    def should_accept(

        self,

        probability

    ):

        return probability >= self.threshold

    # --------------------------------------------------

    def statistics(self):

        return {

            "threshold": self.threshold,

            "samples": len(self.history)

        }

    # --------------------------------------------------

    def reset(self):

        self.history = []

        self.threshold = 0.50