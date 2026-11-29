"""
Evaluate XGBoost

Evaluates the trained Decision Engine
using test.csv.
"""

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (

    accuracy_score,

    precision_score,

    recall_score,

    f1_score,

    roc_auc_score,

    confusion_matrix,

    classification_report,

    ConfusionMatrixDisplay,

    RocCurveDisplay

)


class ModelEvaluator:

    def __init__(

        self,

        test_path="datasets/test.csv",

        model_path="models/xgboost_model.pkl"

    ):

        self.test_path = test_path

        self.model_path = model_path

        os.makedirs(

            "graphs",

            exist_ok=True

        )

    ##########################################################

    def load_test_data(self):

        return pd.read_csv(

            self.test_path

        )

    ##########################################################

    def prepare_data(self):

        dataframe = self.load_test_data()

        X = dataframe.drop(

            columns=[

                "question",

                "response",

                "ground_truth",

                "accepted"

            ],

            errors="ignore"

        )

        y = dataframe["accepted"]

        return X, y

    ##########################################################

    def evaluate(self):

        X_test, y_test = self.prepare_data()

        model = joblib.load(

            self.model_path

        )

        predictions = model.predict(

            X_test

        )

        probabilities = model.predict_proba(

            X_test

        )[:,1]

        metrics = {

            "accuracy":

                accuracy_score(

                    y_test,

                    predictions

                ),

            "precision":

                precision_score(

                    y_test,

                    predictions,

                    zero_division=0

                ),

            "recall":

                recall_score(

                    y_test,

                    predictions,

                    zero_division=0

                ),

            "f1":

                f1_score(

                    y_test,

                    predictions,

                    zero_division=0

                ),

            "roc_auc":

                roc_auc_score(

                    y_test,

                    probabilities

                ),

            "confusion_matrix":

                confusion_matrix(

                    y_test,

                    predictions

                ),

            "classification_report":

                classification_report(

                    y_test,

                    predictions,

                    zero_division=0

                )

        }

        ##################################################

        # Confusion Matrix

        ##################################################

        disp = ConfusionMatrixDisplay(

            confusion_matrix=metrics["confusion_matrix"]

        )

        disp.plot()

        plt.savefig(

            "graphs/confusion_matrix.png",

            dpi=300,

            bbox_inches="tight"

        )

        plt.close()

        ##################################################

        # ROC Curve

        ##################################################

        RocCurveDisplay.from_predictions(

            y_test,

            probabilities

        )

        plt.savefig(

            "graphs/roc_curve.png",

            dpi=300,

            bbox_inches="tight"

        )

        plt.close()

        return {

            "metrics": metrics,

            "predictions": predictions,

            "probabilities": probabilities

        }

    ##########################################################

    def print_results(

        self,

        results

    ):

        metrics = results["metrics"]

        print()

        print("="*70)

        print("MODEL EVALUATION")

        print("="*70)

        print()

        print(f"Accuracy  : {metrics['accuracy']:.4f}")

        print(f"Precision : {metrics['precision']:.4f}")

        print(f"Recall    : {metrics['recall']:.4f}")

        print(f"F1 Score  : {metrics['f1']:.4f}")

        print(f"ROC AUC   : {metrics['roc_auc']:.4f}")

        print()

        print("="*70)

        print("CONFUSION MATRIX")

        print("="*70)

        print(metrics["confusion_matrix"])

        print()

        print("="*70)

        print("CLASSIFICATION REPORT")

        print("="*70)

        print(metrics["classification_report"])

        print()

        print("Graphs Saved")

        print("----------------------------")

        print("graphs/confusion_matrix.png")

        print("graphs/roc_curve.png")