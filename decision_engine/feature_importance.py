"""
Feature Importance

Provides feature importance analysis using

1. XGBoost Feature Importance
2. SHAP Explainability
"""

import pandas as pd
import shap
import matplotlib.pyplot as plt

from decision_engine.model_manager import ModelManager
from decision_engine.feature_selector import FeatureSelector


class FeatureImportance:

    def __init__(

        self,

        model_name="xgboost_model.pkl"

    ):

        self.manager = ModelManager()

        self.model = self.manager.load_model(

            model_name

        )

        self.selector = FeatureSelector()

        self.features = self.selector.get_features()

    # --------------------------------------------------

    def global_importance(self):

        importance = self.model.feature_importances_

        dataframe = pd.DataFrame({

            "Feature": self.features,

            "Importance": importance

        })

        dataframe = dataframe.sort_values(

            by="Importance",

            ascending=False

        )

        dataframe.reset_index(

            drop=True,

            inplace=True

        )

        return dataframe

    # --------------------------------------------------

    def print_importance(self):

        importance = self.global_importance()

        print("=" * 70)
        print("GLOBAL FEATURE IMPORTANCE")
        print("=" * 70)

        for _, row in importance.iterrows():

            print(

                f"{row['Feature']:<35}"

                f"{row['Importance']:.4f}"

            )

    # --------------------------------------------------

    def plot_importance(self):

        importance = self.global_importance()

        plt.figure(figsize=(10,6))

        plt.barh(

            importance["Feature"],

            importance["Importance"]

        )

        plt.xlabel("Importance")

        plt.ylabel("Feature")

        plt.title("XGBoost Feature Importance")

        plt.gca().invert_yaxis()

        plt.tight_layout()

        plt.show()

    # --------------------------------------------------

    def shap_values(

        self,

        feature_dataframe

    ):

        explainer = shap.TreeExplainer(

            self.model

        )

        values = explainer.shap_values(

            feature_dataframe

        )

        return values

    # --------------------------------------------------

    def shap_summary(

        self,

        feature_dataframe

    ):

        explainer = shap.TreeExplainer(

            self.model

        )

        values = explainer.shap_values(

            feature_dataframe

        )

        shap.summary_plot(

            values,

            feature_dataframe,

            show=True

        )

    # --------------------------------------------------

    def explain_single_prediction(

        self,

        feature_dataframe

    ):

        explainer = shap.TreeExplainer(

            self.model

        )

        values = explainer.shap_values(

            feature_dataframe

        )

        shap.plots.waterfall(

            shap.Explanation(

                values[0],

                base_values=explainer.expected_value,

                data=feature_dataframe.iloc[0],

                feature_names=self.features

            )

        )