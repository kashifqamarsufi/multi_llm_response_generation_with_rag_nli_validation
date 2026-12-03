"""Load a trained decision model and enforce its inference feature schema."""

import numpy as np
import pandas as pd

from decision_engine.model_manager import ModelManager
from feature_engineering.feature_vector import FeatureVector


class XGBoostPredictor:
    def __init__(self, model_name="xgboost_grouped.pkl"):
        self.vectorizer = FeatureVector()
        self.manager = ModelManager()
        self.reload_model(model_name)

    def reload_model(self, model_name="xgboost_grouped.pkl"):
        model = self.manager.load_model(model_name)
        if model is None:
            raise RuntimeError(f"Unable to load decision model: {model_name}")
        expected = self.vectorizer.feature_names()
        actual = getattr(model, "feature_names_in_", None)
        if actual is None or list(actual) != expected:
            raise ValueError("Decision model feature schema does not match the pipeline")
        if list(getattr(model, "classes_", [])) != [0, 1]:
            raise ValueError("Decision model must expose binary classes [0, 1]")
        self.model = model
        self.has_model = True

    def prepare_features(self, feature_dictionary):
        names = self.vectorizer.feature_names()
        if isinstance(feature_dictionary, dict):
            missing = set(names) - feature_dictionary.keys()
            if missing:
                raise ValueError(f"Missing decision features: {sorted(missing)}")
            values = [feature_dictionary[name] for name in names]
        else:
            values = list(feature_dictionary)
            if len(values) != len(names):
                raise ValueError("Incorrect decision feature count")
        values = np.asarray(values, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Decision features must be finite")
        return pd.DataFrame([values], columns=names)

    def predict(self, feature_dictionary):
        X = self.prepare_features(feature_dictionary)
        prediction = int(self.model.predict(X)[0])
        probability = float(self.model.predict_proba(X)[0][1])
        return {
            "prediction": prediction,
            "decision": "ACCEPT" if prediction == 1 else "REJECT",
            "accept_probability": probability,
            "reject_probability": 1.0 - probability,
        }

    def predict_probability(self, feature_dictionary):
        result = self.predict(feature_dictionary)
        return {
            "reject": result["reject_probability"],
            "accept": result["accept_probability"],
        }
