"""
Fact Validator

Runs all validation modules and returns
their individual outputs.

This module DOES NOT make the final decision.
It only extracts validation features that
will later be used by the XGBoost ranker.
"""

from validation.nli_validation import NLIValidator
from validation.entity_validator import EntityValidator
from validation.number_validator import NumberValidator
from validation.semantic_validator import SemanticValidator


class FactValidator:

    def __init__(self):

        self.nli = NLIValidator()

        self.entity = EntityValidator()

        self.number = NumberValidator()

        self.semantic = SemanticValidator()

    # --------------------------------------------------

    def validate(
        self,
        response,
        retrieved_context
    ):

        # ------------------------------------------
        # NLI
        # ------------------------------------------

        nli_result = self.nli.verify(

            response=response,

            rag_context=retrieved_context

        )

        # ------------------------------------------
        # Entity Validation
        # ------------------------------------------

        entity_result = self.entity.compare(

            response,

            retrieved_context

        )

        # ------------------------------------------
        # Number Validation
        # ------------------------------------------

        number_result = self.number.compare(

            response,

            retrieved_context

        )

        # ------------------------------------------
        # Semantic Validation
        # ------------------------------------------

        semantic_result = self.semantic.compare(

            response,

            retrieved_context

        )

        # ------------------------------------------

        return {

            # ---------- NLI ----------

            "prediction":
                nli_result["prediction"],

            "confidence":
                nli_result["confidence"],

            "entailment":
                nli_result["entailment"],

            "neutral":
                nli_result["neutral"],

            "contradiction":
                nli_result["contradiction"],

            # ---------- Entity ----------

            "entity_similarity":
                entity_result["entity_similarity"],

            "matched_entities":
                entity_result["matched_entities"],

            "missing_entities":
                entity_result["missing_entities"],

            "extra_entities":
                entity_result["extra_entities"],

            # ---------- Number ----------

            "number_similarity":
                number_result["number_similarity"],

            "matched_numbers":
                number_result["matched_numbers"],

            "missing_numbers":
                number_result["missing_numbers"],

            "extra_numbers":
                number_result["extra_numbers"],

            # ---------- Semantic ----------

            "semantic_similarity":
                semantic_result["semantic_similarity"]

        }

    # --------------------------------------------------

    def feature_vector(
        self,
        response,
        retrieved_context
    ):

        result = self.validate(

            response,

            retrieved_context

        )

        return {

            "entailment":
                result["entailment"],

            "neutral":
                result["neutral"],

            "contradiction":
                result["contradiction"],

            "entity_similarity":
                result["entity_similarity"],

            "number_similarity":
                result["number_similarity"],

            "semantic_similarity":
                result["semantic_similarity"]

        }