"""
Synthesizer

Main orchestrator of the synthesis module.

"""

from synthesis.semantic_combiner import SemanticCombiner
from synthesis.consensus import Consensus


class Synthesizer:

    def __init__(self):

        self.combiner = SemanticCombiner()

        self.consensus = Consensus()

    # -----------------------------------------------------

    def synthesize(

        self,

        selected_responses

    ):

        """
        Parameters
        ----------
        selected_responses : dict

        Example

        {
            "tinyllama": "...",

            "mistral": "...",

            "phi3": "..."
        }

        Returns
        -------
        dict
        """

        # ----------------------------------------
        # Semantic Combination
        # ----------------------------------------

        combine_result = self.combiner.combine(

            selected_responses

        )

        # ----------------------------------------
        # Consensus
        # ----------------------------------------

        consensus_result = self.consensus.evaluate(

            selected_responses

        )

        # ----------------------------------------
        # Final Output
        # ----------------------------------------

        return {

            "combined_response":

                combine_result["combined_response"],

            "selected_sentences":

                combine_result["selected_sentences"],

            "sentence_sources":

                combine_result["sentence_sources"],

            "sentence_similarity":

                combine_result["sentence_similarity"],

            "similarity_matrix":

                consensus_result["similarity_matrix"],

            "pairwise_scores":

                consensus_result["pairwise_scores"],

            "average_scores":

                consensus_result["average_scores"],

            "consensus_score":

                consensus_result["consensus_score"]

        }