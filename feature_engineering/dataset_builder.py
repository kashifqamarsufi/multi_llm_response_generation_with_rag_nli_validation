"""
CSV Logger

Automatically stores every feature vector
into a CSV dataset.

Each query from each LLM becomes one row.
"""

import os
import csv


class CSVLogger:

    def __init__(self, save_directory="datasets"):

        self.save_directory = save_directory

        os.makedirs(
            self.save_directory,
            exist_ok=True
        )

        self.csv_path = os.path.join(

            self.save_directory,

            "training_dataset.csv"

        )

    # --------------------------------------------------

    def initialize(self, feature_names):

        if os.path.exists(self.csv_path):

            return

        header = [

            "query",

            "model_name",

            "response",

            "retrieved_context"

        ]

        header.extend(feature_names)

        header.append("selected")

        with open(

            self.csv_path,

            "w",

            newline="",

            encoding="utf-8"

        ) as file:

            writer = csv.writer(file)

            writer.writerow(header)

    # --------------------------------------------------

    def append(

        self,

        feature_dictionary,

        feature_vector,

        feature_names,

        selected=0

    ):

        self.initialize(feature_names)

        row = [

            feature_dictionary.get("query", ""),

            feature_dictionary.get("model_name", ""),

            feature_dictionary.get("response", ""),

            feature_dictionary.get("retrieved_context", "")

        ]

        row.extend(feature_vector)

        row.append(selected)

        with open(

            self.csv_path,

            "a",

            newline="",

            encoding="utf-8"

        ) as file:

            writer = csv.writer(file)

            writer.writerow(row)

    # --------------------------------------------------

    def get_dataset_path(self):

        return self.csv_path