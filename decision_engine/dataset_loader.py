"""
Dataset Loader

Loads the feature dataset for training the
XGBoost decision engine.
"""

import pandas as pd

from sklearn.model_selection import train_test_split


class DatasetLoader:

    def __init__(self, csv_path):

        self.csv_path = csv_path

        self.data = None

    # -------------------------------------------------

    def load(self):

        self.data = pd.read_csv(self.csv_path)

        return self.data

    # -------------------------------------------------

    def get_feature_columns(self):

        return [

            "entailment",
            "neutral",
            "contradiction",

            "entity_similarity",
            "matched_entity_count",
            "missing_entity_count",
            "extra_entity_count",

            "number_similarity",
            "matched_number_count",
            "missing_number_count",
            "extra_number_count",

            "semantic_similarity"

            # Add future features here:
            # retrieval_score
            # self_consistency
            # response_similarity
            # etc.
        ]

    # -------------------------------------------------

    def get_target_column(self):

        return "accepted"

    # -------------------------------------------------

    def prepare(self):

        if self.data is None:

            self.load()

        X = self.data[

            self.get_feature_columns()

        ]

        y = self.data[

            self.get_target_column()

        ]

        return X, y

    # -------------------------------------------------

    def split(

        self,

        test_size=0.20,

        random_state=42

    ):

        X, y = self.prepare()

        return train_test_split(

            X,

            y,

            test_size=test_size,

            random_state=random_state,

            stratify=y

        )