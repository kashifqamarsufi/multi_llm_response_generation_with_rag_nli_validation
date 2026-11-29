"""
Metrics

Computes evaluation metrics for the
XGBoost Decision Engine.
"""

from sklearn.metrics import (

    accuracy_score,

    precision_score,

    recall_score,

    f1_score,

    roc_auc_score,

    confusion_matrix,

    classification_report

)


class Metrics:

    def __init__(self):
        pass

    # --------------------------------------------------

    def evaluate(

        self,

        y_true,

        y_pred,

        y_probability=None

    ):

        results = {

            "accuracy":

                accuracy_score(

                    y_true,

                    y_pred

                ),

            "precision":

                precision_score(

                    y_true,

                    y_pred,

                    zero_division=0

                ),

            "recall":

                recall_score(

                    y_true,

                    y_pred,

                    zero_division=0

                ),

            "f1_score":

                f1_score(

                    y_true,

                    y_pred,

                    zero_division=0

                ),

            "confusion_matrix":

                confusion_matrix(

                    y_true,

                    y_pred

                ),

            "classification_report":

                classification_report(

                    y_true,

                    y_pred,

                    zero_division=0,

                    output_dict=True

                )

        }

        if y_probability is not None:

            try:

                results["roc_auc"] = roc_auc_score(

                    y_true,

                    y_probability

                )

            except Exception:

                results["roc_auc"] = None

        return results

    # --------------------------------------------------

    def print_metrics(

        self,

        metrics

    ):

        print("=" * 70)
        print("MODEL METRICS")
        print("=" * 70)

        print(

            f"Accuracy      : "

            f"{metrics['accuracy']:.4f}"

        )

        print(

            f"Precision     : "

            f"{metrics['precision']:.4f}"

        )

        print(

            f"Recall        : "

            f"{metrics['recall']:.4f}"

        )

        print(

            f"F1 Score      : "

            f"{metrics['f1_score']:.4f}"

        )

        if "roc_auc" in metrics:

            if metrics["roc_auc"] is not None:

                print(

                    f"ROC-AUC       : "

                    f"{metrics['roc_auc']:.4f}"

                )

        print()

        print("Confusion Matrix")

        print(metrics["confusion_matrix"])

    # --------------------------------------------------

    def get_confusion_matrix(

        self,

        y_true,

        y_pred

    ):

        return confusion_matrix(

            y_true,

            y_pred

        )

    # --------------------------------------------------

    def get_classification_report(

        self,

        y_true,

        y_pred

    ):

        return classification_report(

            y_true,

            y_pred,

            zero_division=0,

            output_dict=True

        )