"""
XGBoost Predictor

Loads a trained XGBoost model and predicts
whether a generated response should be
accepted or rejected.
"""

import pandas as pd

from decision_engine.model_manager import ModelManager
from feature_engineering.feature_vector import FeatureVector


class XGBoostPredictor:

    def __init__(

        self,

        model_name="xgboost_model.pkl"

    ):

        self.vectorizer = FeatureVector()

        self.manager = ModelManager()

        try:
            self.model = self.manager.load_model(
                model_name
            )
        except FileNotFoundError:
            self.model = None

        self.has_model = self.model is not None

    # --------------------------------------------------

    def prepare_features(

        self,

        feature_dictionary

    ):

        if isinstance(feature_dictionary, dict):

            ordered_features = self.vectorizer.as_dictionary(

                feature_dictionary

            )

        else:

            values = list(feature_dictionary)

            if len(values) < len(self.vectorizer.feature_names()):

                values = values + [0] * (

                    len(self.vectorizer.feature_names()) - len(values)

                )

            ordered_features = dict(

                zip(

                    self.vectorizer.feature_names(),

                    values

                )

            )

        return pd.DataFrame(

            [ordered_features],

            columns=self.vectorizer.feature_names()

        )

    # --------------------------------------------------

    def predict(

        self,

        feature_dictionary

    ):

        X = self.prepare_features(

            feature_dictionary

        )

        if not self.has_model:
            return {
                "prediction": 1,
                "decision": "ACCEPT",
                "accept_probability": 0.5,
                "reject_probability": 0.5,
            }

        prediction = int(

            self.model.predict(X)[0]

        )

        probability = float(

            self.model.predict_proba(X)[0][1]

        )

        return {

            "prediction": prediction,

            "decision":

                "ACCEPT"

                if prediction == 1

                else

                "REJECT",

            "accept_probability":

                probability,

            "reject_probability":

                1.0 - probability

        }

    # --------------------------------------------------

    def predict_probability(

        self,

        feature_dictionary

    ):

        X = self.prepare_features(

            feature_dictionary

        )

        if not self.has_model:
            return {
                "reject": 0.5,
                "accept": 0.5,
            }

        probability = self.model.predict_proba(

            X

        )[0]

        return {

            "reject": float(probability[0]),

            "accept": float(probability[1])

        }

    # --------------------------------------------------

    def reload_model(

        self,

        model_name="xgboost_model.pkl"

    ):

        self.model = self.manager.load_model(

            model_name

        )