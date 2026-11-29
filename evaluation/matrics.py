"""
Evaluation Metrics

Computes all benchmark metrics for

• TinyLlama
• Mistral
• Phi3
• Our Pipeline
"""

import pandas as pd

try:
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
    )
    SKLEARN_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency fallback
    SKLEARN_AVAILABLE = False

    def accuracy_score(y_true, y_pred):
        if not y_true:
            return 0.0
        return sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)

    def precision_score(y_true, y_pred, zero_division=0):
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == b == 1)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
        if tp + fp == 0:
            return float(zero_division)
        return tp / (tp + fp)

    def recall_score(y_true, y_pred, zero_division=0):
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == b == 1)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
        if tp + fn == 0:
            return float(zero_division)
        return tp / (tp + fn)

    def f1_score(y_true, y_pred, zero_division=0):
        precision = precision_score(y_true, y_pred, zero_division=zero_division)
        recall = recall_score(y_true, y_pred, zero_division=zero_division)
        if precision + recall == 0:
            return 0.0
        return 2 * (precision * recall) / (precision + recall)

    def confusion_matrix(y_true, y_pred):
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == b == 1)
        tn = sum(1 for a, b in zip(y_true, y_pred) if a == b == 0)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
        return [[tn, fp], [fn, tp]]


class BenchmarkMetrics:

    def __init__(self):

        pass

    ###########################################################

    def evaluate_system(

        self,

        dataframe,

        system_name

    ):

        df = dataframe[

            dataframe["system"] == system_name

        ]

        y_true = [1] * len(df)

        y_pred = df["accepted"].tolist()

        accuracy = accuracy_score(

            y_true,

            y_pred

        )

        precision = precision_score(

            y_true,

            y_pred,

            zero_division=0

        )

        recall = recall_score(

            y_true,

            y_pred,

            zero_division=0

        )

        f1 = f1_score(

            y_true,

            y_pred,

            zero_division=0

        )

        hallucination_rate = (

            1 - accuracy

        )

        average_similarity = (

            df["semantic_similarity"]

            .mean()

        )

        average_latency = (

            df["latency_ms"]

            .fillna(0)

            .mean()

        )

        cm = confusion_matrix(

            y_true,

            y_pred

        )

        return {

            "system": system_name,

            "accuracy": accuracy,

            "factual_accuracy": accuracy,

            "precision": precision,

            "recall": recall,

            "f1_score": f1,

            "hallucination_rate":

                hallucination_rate,

            "semantic_similarity":

                average_similarity,

            "latency":

                average_latency,

            "confusion_matrix":

                cm

        }

    ###########################################################

    def evaluate_all(

        self,

        benchmark_csv

    ):

        dataframe = pd.read_csv(

            benchmark_csv

        )

        systems = sorted(

            dataframe["system"].unique()

        )

        summary = []

        for system in systems:

            result = self.evaluate_system(

                dataframe,

                system

            )

            summary.append(

                result

            )

        return summary

    ###########################################################

    def save_summary(

        self,

        summary,

        output_file

    ):

        rows = []

        for item in summary:

            rows.append({

                "System":

                    item["system"],

                "Accuracy":

                    item["accuracy"],

                "Factual Accuracy":

                    item.get("factual_accuracy", item["accuracy"]),

                "Precision":

                    item["precision"],

                "Recall":

                    item["recall"],

                "F1":

                    item["f1_score"],

                "Hallucination Rate":

                    item["hallucination_rate"],

                "Semantic Similarity":

                    item["semantic_similarity"],

                "Latency":

                    item["latency"]

            })

        dataframe = pd.DataFrame(

            rows

        )

        dataframe.to_csv(

            output_file,

            index=False

        )

        return dataframe