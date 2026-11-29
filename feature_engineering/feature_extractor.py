"""
Feature Extractor

Collects all features produced by
different modules into one dictionary.

This dictionary becomes the input
for XGBoost and is also saved
into the dataset.
"""


class FeatureExtractor:

    def __init__(self):
        pass

    # --------------------------------------------------

    def extract(

        self,

        query,

        model_name,

        response,

        retrieved_context,

        retrieval_result,

        validation_result,

        generation_result=None

    ):

        features = {}

        # ---------------------------------------------
        # Metadata
        # ---------------------------------------------

        features["query"] = query

        features["model_name"] = model_name

        features["response"] = response

        features["retrieved_context"] = retrieved_context

        # ---------------------------------------------
        # Generation Features
        # ---------------------------------------------

        if generation_result is not None:

            features["self_consistency"] = generation_result.get(
                "self_consistency", 0.0
            )

            features["consensus_score"] = generation_result.get(
                "consensus_score", 0.0
            )

            features["semantic_combination"] = generation_result.get(
                "semantic_combination", 0.0
            )

        else:

            features["self_consistency"] = 0.0
            features["consensus_score"] = 0.0
            features["semantic_combination"] = 0.0

        # ---------------------------------------------
        # Retrieval Features
        # ---------------------------------------------

        features["retrieval_score"] = retrieval_result.get(
            "retrieval_score", 0.0
        )

        features["documents_retrieved"] = retrieval_result.get(
            "documents_retrieved", 0
        )

        features["context_length"] = retrieval_result.get(
            "context_length", 0
        )

        # ---------------------------------------------
        # Validation Features
        # ---------------------------------------------

        features["entailment"] = validation_result.get(
            "entailment", 0.0
        )

        features["neutral"] = validation_result.get(
            "neutral", 0.0
        )

        features["contradiction"] = validation_result.get(
            "contradiction", 0.0
        )

        features["entity_similarity"] = validation_result.get(
            "entity_similarity", 0.0
        )

        features["number_similarity"] = validation_result.get(
            "number_similarity", 0.0
        )

        features["semantic_similarity"] = validation_result.get(
            "semantic_similarity", 0.0
        )

        features["matched_entity_count"] = validation_result.get(
            "matched_entity_count", 0
        )

        features["missing_entity_count"] = validation_result.get(
            "missing_entity_count", 0
        )

        features["extra_entity_count"] = validation_result.get(
            "extra_entity_count", 0
        )

        features["matched_number_count"] = validation_result.get(
            "matched_number_count", 0
        )

        features["missing_number_count"] = validation_result.get(
            "missing_number_count", 0
        )

        features["extra_number_count"] = validation_result.get(
            "extra_number_count", 0
        )

        return features