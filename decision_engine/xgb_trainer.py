"""
XGBoost Trainer

Trains the decision engine using the
validation feature dataset.
"""

import xgboost as xgb

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from decision_engine.dataset_loader import DatasetLoader
from decision_engine.feature_selector import FeatureSelector
from decision_engine.model_manager import ModelManager


class XGBoostTrainer:

    def __init__(

        self,

        dataset_path,

        model_name="xgboost_model.pkl"

    ):

        self.dataset_path = dataset_path

        self.model_name = model_name

        self.selector = FeatureSelector()

        self.manager = ModelManager()

        self.model = xgb.XGBClassifier(

            objective="binary:logistic",

            n_estimators=300,

            max_depth=6,

            learning_rate=0.05,

            subsample=0.8,

            colsample_bytree=0.8,

            random_state=42,

            eval_metric="logloss"

        )

    # --------------------------------------------------

    def train(self):

        loader = DatasetLoader(

            self.dataset_path

        )

        loader.load()

        X_train, X_test, y_train, y_test = loader.split()

        selected = self.selector.get_features()

        X_train = X_train[selected]

        X_test = X_test[selected]

        self.model.fit(

            X_train,

            y_train

        )

        predictions = self.model.predict(

            X_test

        )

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

            "confusion_matrix":

                confusion_matrix(

                    y_test,

                    predictions

                )

        }

        self.manager.save_model(

            self.model,

            self.model_name

        )

        return metrics

    # --------------------------------------------------

    def feature_importance(self):

        importance = self.model.feature_importances_

        names = self.selector.get_features()

        ranking = list(

            zip(

                names,

                importance

            )

        )

        ranking.sort(

            key=lambda x: x[1],

            reverse=True

        )

        return ranking