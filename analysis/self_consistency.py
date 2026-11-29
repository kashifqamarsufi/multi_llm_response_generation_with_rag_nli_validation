"""
analysis/self_consistency.py

Evaluates the self-consistency of responses generated
by a single LLM.

Input:
    4 responses from one LLM

Output:
    - similarity matrix
    - average similarity scores
    - self consistency score
    - ranked responses
    - best response
"""

import numpy as np

from analysis.similarity import (
    analyze
)


class SelfConsistency:

    def __init__(self):
        pass

    # ----------------------------------------------------
    # Evaluate Responses
    # ----------------------------------------------------

    def evaluate(
        self,
        responses: list[str]
    ) -> dict:

        if len(responses) < 2:

            raise ValueError(
                "Need at least two responses."
            )

        similarity = analyze(responses)

        similarity_matrix = similarity[
            "similarity_matrix"
        ]

        average_scores = similarity[
            "average_scores"
        ]

        overall_similarity = similarity[
            "overall_similarity"
        ]

        statistics = similarity[
            "statistics"
        ]

        pairwise_scores = similarity[
            "pairwise_scores"
        ]

        # ----------------------------------------------
        # Best Response
        # ----------------------------------------------

        best_index = int(
            np.argmax(
                average_scores
            )
        )

        best_response = responses[
            best_index
        ]

        # ----------------------------------------------
        # Ranking
        # ----------------------------------------------

        ranking = []

        for idx, (response, score) in enumerate(

            zip(
                responses,
                average_scores
            )

        ):

            ranking.append(

                {

                    "response_id":
                        f"R{idx+1}",

                    "index":
                        idx,

                    "score":
                        float(score),

                    "response":
                        response

                }

            )

        ranking.sort(

            key=lambda x: x["score"],

            reverse=True

        )

        # ----------------------------------------------
        # Self Consistency
        # ----------------------------------------------

        self_consistency = float(
            np.mean(
                average_scores
            )
        )

        return {

            "best_response":
                best_response,

            "best_index":
                best_index,

            "best_score":
                float(
                    average_scores[
                        best_index
                    ]
                ),

            "self_consistency":
                self_consistency,

            "ranking":
                ranking,

            "average_scores":
                average_scores,

            "similarity_matrix":
                similarity_matrix,

            "pairwise_scores":
                pairwise_scores,

            "overall_similarity":
                overall_similarity,

            "statistics":
                statistics

        }