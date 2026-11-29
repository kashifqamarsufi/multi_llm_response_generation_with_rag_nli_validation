"""
Feature Vector

Converts extracted features into a
fixed-length numerical vector suitable
for XGBoost training and inference.
"""


class FeatureVector:

    def __init__(self):

        # Order MUST NEVER change.
        # XGBoost depends on this exact order.

        self.feature_order = [

            # -----------------------------
            # Generation
            # -----------------------------

            "self_consistency",

            "consensus_score",

            "semantic_combination",

            # -----------------------------
            # Retrieval
            # -----------------------------

            "retrieval_score",

            "documents_retrieved",

            "context_length",

            # -----------------------------
            # NLI
            # -----------------------------

            "entailment",

            "neutral",

            "contradiction",

            # -----------------------------
            # Entity Validation
            # -----------------------------

            "entity_similarity",

            "matched_entity_count",

            "missing_entity_count",

            "extra_entity_count",

            # -----------------------------
            # Number Validation
            # -----------------------------

            "number_similarity",

            "matched_number_count",

            "missing_number_count",

            "extra_number_count",

            # -----------------------------
            # Semantic Validation
            # -----------------------------

            "semantic_similarity"

        ]

    # --------------------------------------------------

    def transform(self, feature_dict):

        vector = []

        for feature in self.feature_order:

            value = feature_dict.get(feature, 0)

            if value is None:

                value = 0

            vector.append(value)

        return vector

    # --------------------------------------------------

    def feature_names(self):

        return self.feature_order

    # --------------------------------------------------

    def as_dictionary(self, feature_dict):

        ordered = {}

        for feature in self.feature_order:

            ordered[feature] = feature_dict.get(feature, 0)

        return ordered