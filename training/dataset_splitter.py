"""
Train Test Split

Splits the generated dataset into

1. Training Set
2. Testing Set

for XGBoost training and evaluation.
"""

import os
import pandas as pd

from sklearn.model_selection import train_test_split


class DatasetSplitter:

    def __init__(

        self,

        dataset_path="datasets/training_dataset.csv",

        train_path="datasets/train.csv",

        test_path="datasets/test.csv",

        test_size=0.20,

        random_state=42

    ):

        self.dataset_path = dataset_path

        self.train_path = train_path

        self.test_path = test_path

        self.test_size = test_size

        self.random_state = random_state

    # --------------------------------------------------

    def split(self):

        # ----------------------------------------------
        # Check dataset exists
        # ----------------------------------------------

        if not os.path.exists(self.dataset_path):

            raise FileNotFoundError(

                f"Dataset not found: {self.dataset_path}"

            )

        # ----------------------------------------------
        # Create output directory if needed
        # ----------------------------------------------

        os.makedirs(

            os.path.dirname(self.train_path),

            exist_ok=True

        )

        # ----------------------------------------------
        # Load dataset
        # ----------------------------------------------

        dataframe = pd.read_csv(

            self.dataset_path

        )

        if len(dataframe) == 0:

            raise ValueError(

                "Training dataset is empty."

            )

        # ----------------------------------------------
        # Train/Test Split
        # ----------------------------------------------

        train_df, test_df = train_test_split(

            dataframe,

            test_size=self.test_size,

            shuffle=True,

            stratify=dataframe["accepted"],

            random_state=self.random_state

        )

        # ----------------------------------------------
        # Save CSVs
        # ----------------------------------------------

        train_df.to_csv(

            self.train_path,

            index=False

        )

        test_df.to_csv(

            self.test_path,

            index=False

        )

        # ----------------------------------------------
        # Summary
        # ----------------------------------------------

        return {

            "total_samples": len(dataframe),

            "training_samples": len(train_df),

            "testing_samples": len(test_df),

            "accepted_train": int(train_df["accepted"].sum()),

            "accepted_test": int(test_df["accepted"].sum()),

            "train_path": self.train_path,

            "test_path": self.test_path

        }

    # --------------------------------------------------

    def load_train(self):

        if not os.path.exists(self.train_path):

            raise FileNotFoundError(

                self.train_path

            )

        return pd.read_csv(

            self.train_path

        )

    # --------------------------------------------------

    def load_test(self):

        if not os.path.exists(self.test_path):

            raise FileNotFoundError(

                self.test_path

            )

        return pd.read_csv(

            self.test_path

        )

    # --------------------------------------------------

    def statistics(self):

        train_df = self.load_train()

        test_df = self.load_test()

        return {

            "train_samples": len(train_df),

            "test_samples": len(test_df),

            "train_accept_rate": train_df["accepted"].mean(),

            "test_accept_rate": test_df["accepted"].mean()

        }