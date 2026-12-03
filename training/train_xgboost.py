"""
Train XGBoost Decision Engine
"""

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from pathlib import Path
from training.dataset_splitter import grouped_split
from feature_engineering.feature_vector import FeatureVector

ROOT = Path(__file__).resolve().parent


class XGBoostTrainer:

    def __init__(

        self,

        train_path=ROOT / "datasets/grouped/train.csv",

        model_path=ROOT / "models/xgboost_grouped.pkl",

        importance_path=ROOT / "graphs/grouped_feature_importance.png"

    ):

        self.train_path = train_path

        self.model_path = model_path

        self.importance_path = importance_path

        Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.importance_path).parent.mkdir(parents=True, exist_ok=True)

    ########################################################

    def load_training_data(self):

        return pd.read_csv(

            self.train_path

        )

    ########################################################

    def prepare_data(self):

        dataframe = self.load_training_data()

        return dataframe[FeatureVector().feature_names()], dataframe["accepted"]

    ########################################################

    def train(self):

        train, val = grouped_split(self.load_training_data())
        names = FeatureVector().feature_names()
        X_train, y_train = train[names], train["accepted"]
        X_val, y_val = val[names], val["accepted"]

        positives = y_train.sum()

        negatives = len(y_train) - positives

        scale = negatives / positives

        print()

        print("=" * 70)
        print("TRAINING XGBOOST")
        print("=" * 70)

        print(f"\nTraining Samples : {len(y_train)}")
        print(f"Positive Samples : {positives}")
        print(f"Negative Samples : {negatives}")
        print(f"scale_pos_weight : {scale:.2f}")

        ####################################################

        model = XGBClassifier(

            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_estimators=150,
            max_depth=3,
            learning_rate=0.10,
            subsample=0.9,
            colsample_bytree=0.9,
            min_child_weight=3,
            reg_lambda=1.0,
            reg_alpha=0.1,
            gamma=0.2,
            scale_pos_weight=scale,
            nthread=4,
        )

        model.fit(

            X_train,

            y_train,
            verbose=False,

        )

        ####################################################

        train_predictions = model.predict(

            X_train

        )

        val_predictions = model.predict(

            X_val

        )

        train_accuracy = accuracy_score(

            y_train,

            train_predictions

        )

        val_accuracy = accuracy_score(

            y_val,

            val_predictions

        )

        val_precision = precision_score(

            y_val,

            val_predictions,

            zero_division=0

        )

        val_recall = recall_score(

            y_val,

            val_predictions,

            zero_division=0

        )

        val_f1 = f1_score(

            y_val,

            val_predictions,

            zero_division=0

        )

        val_roc_auc = roc_auc_score(

            y_val,

            model.predict_proba(X_val)[:, 1]

        )

        ####################################################

        joblib.dump(

            model,

            self.model_path

        )

        ####################################################

        self.plot_feature_importance(

            model,

            X_train.columns

        )

        ####################################################

        print()

        print("=" * 70)
        print("TRAINING COMPLETED")
        print("=" * 70)

        print(f"\nTraining Accuracy : {train_accuracy:.4f}")
        print(f"Validation Accuracy : {val_accuracy:.4f}")
        print(f"Validation Precision : {val_precision:.4f}")
        print(f"Validation Recall : {val_recall:.4f}")
        print(f"Validation F1 : {val_f1:.4f}")
        print(f"Validation ROC-AUC : {val_roc_auc:.4f}")
        print(f"Model Saved       : {self.model_path}")
        print(f"Importance Graph  : {self.importance_path}")

        return model

    ########################################################

    def plot_feature_importance(

        self,

        model,

        feature_names

    ):

        importance = model.feature_importances_

        indices = importance.argsort()[::-1]

        plt.figure(figsize=(12,6))

        plt.bar(

            range(len(indices)),

            importance[indices]

        )

        plt.xticks(

            range(len(indices)),

            feature_names[indices],

            rotation=90

        )

        plt.title("XGBoost Feature Importance")

        plt.tight_layout()

        plt.savefig(

            self.importance_path,

            dpi=300

        )

        plt.close()