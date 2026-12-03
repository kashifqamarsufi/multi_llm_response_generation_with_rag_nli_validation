import unittest
from unittest.mock import patch

import pandas as pd

from training.dataset_splitter import grouped_split, question_key
from decision_engine.xcb_predictor import XGBoostPredictor
from feature_engineering.feature_vector import FeatureVector


class IntegrityTests(unittest.TestCase):
    def test_question_groups_are_disjoint_and_repeatable(self):
        frame = pd.DataFrame([
            {"question": question, "accepted": label}
            for i in range(20)
            for question, label in [(f"Question {i}?", 1), (f" QUESTION  {i}? ", 0)]
        ])
        train, test = grouped_split(frame)
        self.assertFalse(set(train.question.map(question_key)) &
                         set(test.question.map(question_key)))
        self.assertEqual(len(train) + len(test), len(frame))
        again, _ = grouped_split(frame)
        self.assertEqual(train.index.tolist(), again.index.tolist())

    @patch("decision_engine.xcb_predictor.ModelManager")
    def test_missing_model_does_not_accept(self, manager):
        manager.return_value.load_model.return_value = None
        with self.assertRaises(RuntimeError):
            XGBoostPredictor()
        manager.return_value.load_model.side_effect = FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            XGBoostPredictor()

    @patch("decision_engine.xcb_predictor.ModelManager")
    def test_feature_schema_is_checked(self, manager):
        model = manager.return_value.load_model.return_value
        model.feature_names_in_ = FeatureVector().feature_names()
        model.classes_ = [0, 1]
        predictor = XGBoostPredictor()
        with self.assertRaises(ValueError):
            predictor.prepare_features({"entailment": 1})
        model.feature_names_in_ = ["wrong"]
        with self.assertRaises(ValueError):
            XGBoostPredictor()


if __name__ == "__main__":
    unittest.main()
