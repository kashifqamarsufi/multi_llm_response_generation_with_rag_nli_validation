"""
Feature Selector

Selects which features will be used
for XGBoost training and prediction.
"""

from feature_engineering.feature_vector import FeatureVector


class FeatureSelector:

    def __init__(self):

        self.features = list(FeatureVector().feature_names())

    # --------------------------------------------------

    def get_features(self):

        return self.features

    # --------------------------------------------------

    def add_feature(self, feature_name):

        if feature_name not in self.features:

            self.features.append(feature_name)

    # --------------------------------------------------

    def remove_feature(self, feature_name):

        if feature_name in self.features:

            self.features.remove(feature_name)

    # --------------------------------------------------

    def feature_count(self):

        return len(self.features)

    # --------------------------------------------------

    def print_features(self):

        print("\nSelected Features\n")

        for index, feature in enumerate(self.features, start=1):

            print(f"{index:2}. {feature}")