"""
Graph Generator

Creates benchmark graphs for

• Accuracy
• Precision
• Recall
• F1
• Hallucination Rate
• Semantic Similarity
• Latency

Also creates confusion matrices.
"""

import os

import pandas as pd

import matplotlib.pyplot as plt

try:
    from sklearn.metrics import ConfusionMatrixDisplay
    SKLEARN_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency fallback
    ConfusionMatrixDisplay = None
    SKLEARN_AVAILABLE = False


class GraphGenerator:

    def __init__(

        self,

        output_directory="evaluation/results/graphs"

    ):

        self.output_directory = output_directory

        os.makedirs(

            self.output_directory,

            exist_ok=True

        )

    ###########################################################

    def save_bar_graph(

        self,

        dataframe,

        x,

        y,

        title,

        filename,

        ylabel

    ):

        plt.figure(

            figsize=(8,5)

        )

        plt.bar(

            dataframe[x],

            dataframe[y]

        )

        plt.title(title)

        plt.ylabel(ylabel)

        plt.xlabel("System")

        plt.grid(

            axis="y",

            linestyle="--",

            alpha=0.5

        )

        plt.tight_layout()

        plt.savefig(

            os.path.join(

                self.output_directory,

                filename

            )

        )

        plt.close()

    ###########################################################

    def confusion_matrix(

        self,

        matrix,

        system_name

    ):
        if not SKLEARN_AVAILABLE or ConfusionMatrixDisplay is None:
            print(f"Skipping confusion matrix generation for {system_name} because scikit-learn is unavailable.")
            return

        display = ConfusionMatrixDisplay(

            confusion_matrix=matrix

        )

        display.plot()

        plt.title(

            f"{system_name} Confusion Matrix"

        )

        plt.tight_layout()

        plt.savefig(

            os.path.join(

                self.output_directory,

                f"{system_name.lower()}_confusion_matrix.png"

            )

        )

        plt.close()

    ###########################################################

    def generate(

        self,

        summary_csv,

        metrics_summary

    ):

        dataframe = pd.read_csv(

            summary_csv

        )

        #######################################################

        self.save_bar_graph(

            dataframe,

            "System",

            "Accuracy",

            "Factual Accuracy Comparison",

            "accuracy.png",

            "Factual Accuracy"

        )

        #######################################################

        self.save_bar_graph(

            dataframe,

            "System",

            "Precision",

            "Precision Comparison",

            "precision.png",

            "Precision"

        )

        #######################################################

        self.save_bar_graph(

            dataframe,

            "System",

            "Recall",

            "Recall Comparison",

            "recall.png",

            "Recall"

        )

        #######################################################

        self.save_bar_graph(

            dataframe,

            "System",

            "F1",

            "F1 Score Comparison",

            "f1_score.png",

            "F1"

        )

        #######################################################

        self.save_bar_graph(

            dataframe,

            "System",

            "Hallucination Rate",

            "Hallucination Rate",

            "hallucination_rate.png",

            "Rate"

        )

        #######################################################

        self.save_bar_graph(

            dataframe,

            "System",

            "Semantic Similarity",

            "Semantic Similarity",

            "semantic_similarity.png",

            "Similarity"

        )

        #######################################################

        self.save_bar_graph(

            dataframe,

            "System",

            "Latency",

            "Average Latency",

            "latency.png",

            "Seconds"

        )

        #######################################################

        for metric in metrics_summary:

            self.confusion_matrix(

                metric["confusion_matrix"],

                metric["system"]

            )

        #######################################################

        print()

        print("="*60)

        print("Graphs Generated Successfully")

        print("="*60)

        print()

        print(

            self.output_directory

        )