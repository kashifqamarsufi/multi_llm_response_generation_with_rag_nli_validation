"""

Collects features from previous pipeline stages
to create a feature vector for XGBoost.

This module performs NO calculations.
It only aggregates features.
"""

import numpy as np


class FeatureExtractor:

    def __init__(self):
        pass

    # ----------------------------------------------------
    # Extract Features
    # ----------------------------------------------------

    def extract(
        self,
        self_consistency: dict,
        consensus: dict,
        nli: dict,
        rag: dict
    ) -> dict:

        features = {}

        # ================================================
        # Self Consistency Features
        # ================================================

        features["tinyllama_consistency"] = \
            self_consistency["tinyllama"]["self_consistency"]

        features["mistral_consistency"] = \
            self_consistency["mistral"]["self_consistency"]

        features["phi3_consistency"] = \
            self_consistency["phi3"]["self_consistency"]

        features["avg_self_consistency"] = np.mean([
            features["tinyllama_consistency"],
            features["mistral_consistency"],
            features["phi3_consistency"]
        ])

        # ================================================
        # Semantic Consensus
        # ================================================

        features["semantic_consensus"] = \
            consensus["consensus_score"]

        features["inter_similarity"] = \
            consensus["overall_similarity"]

        # ================================================
        # NLI Scores
        # ================================================

        features["entailment"] = \
            nli["entailment"]

        features["neutral"] = \
            nli["neutral"]

        features["contradiction"] = \
            nli["contradiction"]

        # ================================================
        # RAG Features
        # ================================================

        features["retrieval_confidence"] = \
            rag["retrieval_confidence"]

        features["num_documents"] = \
            rag["documents_retrieved"]

        # ================================================
        # Final Feature Vector
        # ================================================

        feature_vector = [

            features["tinyllama_consistency"],

            features["mistral_consistency"],

            features["phi3_consistency"],

            features["avg_self_consistency"],

            features["semantic_consensus"],

            features["inter_similarity"],

            features["entailment"],

            features["neutral"],

            features["contradiction"],

            features["retrieval_confidence"],

            features["num_documents"]

        ]

        return {

            "features": features,

            "feature_vector": feature_vector

        }