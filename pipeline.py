"""
Master Pipeline

Complete orchestration of the project.

Pipeline Flow

User Query
      â”‚
      â–¼
Generate Responses
      â”‚
      â–¼
Self Consistency
      â”‚
      â–¼
Response Selection
      â”‚
      â–¼
Semantic Synthesis
      â”‚
      â–¼
RAG Retrieval
      â”‚
      â–¼
Validation
      â”‚
      â–¼
Feature Engineering
      â”‚
      â–¼
Decision Engine
      â”‚
      â–¼
Accept
Regenerate
Flag
"""

import asyncio
import time

from state.pipeline_state import PipelineState

from models.generation import NoEligibleSamples
from models.model_manager import ModelManager

from analysis.response_selector import ResponseSelector

from synthesis.synthesizer import Synthesizer

from retrieval.duckduckgo_retriever import DuckDuckGoRetriever

from validation.fact_validator import FactValidator

from feature_engineering.feature_extractor import FeatureExtractor

from decision_engine.decision_engine import DecisionEngine


class Pipeline:

    ###########################################################
    # Constructor
    ###########################################################

    def __init__(

        self,

        max_attempts=3,

        use_decision_engine=True

    ):

        self.max_attempts = max_attempts

        self.use_decision_engine = use_decision_engine

        # ---------------------------------------------
        # Core Modules
        # ---------------------------------------------

        self.model_manager = ModelManager()

        self.selector = ResponseSelector()

        self.synthesizer = Synthesizer()

        self.retriever = DuckDuckGoRetriever()

        self.validator = FactValidator()

        self.extractor = FeatureExtractor()

        # ---------------------------------------------
        # Decision Engine
        # ---------------------------------------------

        if self.use_decision_engine:

            self.decision_engine = DecisionEngine(

                max_attempts=max_attempts

            )

        else:

            self.decision_engine = None

    ###########################################################
    # Create Pipeline State
    ###########################################################

    def assess_candidate(self, features, context, attempt, documents=None, selected=None):
        if self.use_decision_engine and context.strip() and self.validator.nli.available:
            decision = self.decision_engine.decide(features, attempt)
            # Unanimous, verified answers rejected by the proxy go to review.
            # Regenerating them can replace a complete answer with prompt text.
            unanimous = (decision.get("action") == "REGENERATE" and bool(selected)
                         and len(selected) >= 3 and all(
                             text.strip() == features["response"].strip() for text in selected.values()))
            if decision["accepted"] or unanimous:
                from research.evidence import check_response, passages
                from research.relevance import answer_relevance, THRESHOLD
                action = "REGENERATE" if attempt < self.max_attempts else "FLAG"
                try:
                    evidence = documents if documents is not None else [{"url": "context", "content": context}]
                    verification = check_response(features["response"], passages(evidence), self.validator.nli.validate)
                    decision["evidence_check"] = verification
                    if unanimous and not verification["supported"]:
                        return decision
                    if not verification["supported"]:
                        decision.update(accepted=False, reason="insufficient_support", action=action)
                        return decision
                    score = answer_relevance(features["query"], features["response"])
                    decision["relevance_score"] = score
                    if not 0 <= score <= 1:
                        raise ValueError("Invalid relevance score")
                    if unanimous and score >= THRESHOLD:
                        decision.update(action="FLAG", reason="verified_unanimous_proxy_disagreement")
                    elif score < THRESHOLD:
                        decision.update(accepted=False, reason="nonresponsive", action=action)
                except Exception as exc:
                    decision.update(accepted=False, action="FLAG", reason="verifier_error",
                                    error_type=type(exc).__name__)
            return decision
        if not self.use_decision_engine:
            action, reason = "UNASSESSED", "Decision engine disabled"
        else:
            action = "FLAG"
            reason = "No retrieved evidence" if not context.strip() else "NLI unavailable"
        return {"action": action, "reason": reason, "attempt": attempt,
                "accepted": False, "prediction": None, "accept_probability": None,
                "reject_probability": None}

    def create_state(

        self,

        query

    ):

        state = PipelineState()

        state.query = query

        state.retry_count = 0

        state.start_time = time.time()

        state.log("Pipeline Started")

        return state

    ###########################################################
    # Run LLM Generation
    ###########################################################

    async def generate_responses(

        self,

        state,

        num_responses=4,

        temperature=0.8

    ):

        state.log(

            "Generating Responses..."

        )

        state = await self.model_manager.generate_all(

            state,

            num_responses=num_responses,

            temperature=temperature

        )

        return state

    ###########################################################
    # Build Retrieval Metadata
    ###########################################################

    def build_retrieval_result(

        self,

        documents,

        context

    ):

        return {

            "retrieval_score": 1.0 if len(documents) else 0.0,

            "documents_retrieved": len(documents),

            "context_length": len(context)

        }

    ###########################################################
    # Convert Retrieved Documents
    ###########################################################

    def build_context(

        self,

        documents

    ):

        context = []

        for doc in documents:

            if doc.get("content"):

                context.append(

                    doc["content"]

                )

            elif doc.get("snippet"):

                context.append(

                    doc["snippet"]

                )

        return "\n\n".join(context)

    ###########################################################
    # Convert Validation Lists to Counts
    ###########################################################

    def prepare_validation(

        self,

        validation

    ):

        validation["matched_entity_count"] = len(

            validation.get(

                "matched_entities",

                []

            )

        )

        validation["missing_entity_count"] = len(

            validation.get(

                "missing_entities",

                []

            )

        )

        validation["extra_entity_count"] = len(

            validation.get(

                "extra_entities",

                []

            )

        )

        validation["matched_number_count"] = len(

            validation.get(

                "matched_numbers",

                []

            )

        )

        validation["missing_number_count"] = len(

            validation.get(

                "missing_numbers",

                []

            )

        )

        validation["extra_number_count"] = len(

            validation.get(

                "extra_numbers",

                []

            )

        )

        return validation
    ###########################################################
    # One Complete Pipeline Pass
    ###########################################################

    async def execute_once(

        self,

        state,

        retrieved_context,

        retrieval_result

    ):

        # =====================================================
        # 1. Generation
        # =====================================================

        state = await self.generate_responses(state)

        # =====================================================
        # 2. Response Selection
        # =====================================================

        state.log("Selecting Best Responses...")

        selection = self.selector.select(

            state.raw_responses

        )

        state.selected_responses = selection[
            "selected_responses"
        ]

        state.selection_time = time.time()

        # =====================================================
        # 3. Semantic Synthesis
        # =====================================================

        state.log("Synthesizing Responses...")

        synthesis = self.synthesizer.synthesize(

            state.selected_responses

        )

        state.synthesized_response = synthesis[
            "combined_response"
        ]

        state.synthesis_time = time.time()
        if synthesis["consensus_score"] is None:
            state.decision = "FLAG" if self.use_decision_engine else "UNASSESSED"
            state.decision_probability = None
            decision = {
                "action": state.decision,
                "accepted": False,
                "reason": "single_generator_no_consensus",
                "accept_probability": None,
                "attempt": state.retry_count + 1,
            }
            return state, decision, {}, retrieved_context, {}

        # =====================================================
        # Store generation statistics
        # =====================================================

        generation_result = {

            "self_consistency":

                sum(

                    result["self_consistency"]

                    for result in selection[
                        "analysis"
                    ].values()

                )

                /

                len(

                    selection["analysis"]

                ),

            "consensus_score":

                synthesis["consensus_score"],

            "semantic_combination":

                synthesis["consensus_score"]

        }

        # =====================================================
        # 4. Retrieval
        # =====================================================

        state.log("Reusing retrieved evidence")

        # Reuse the evidence snapshot from run() for every attempt.

        # =====================================================
        # 5. Validation
        # =====================================================

        state.log("Running Validation...")

        validation = self.validator.validate(

            response=state.synthesized_response,

            retrieved_context=retrieved_context

        )

        validation = self.prepare_validation(

            validation

        )

        state.entailment_score = validation[
            "entailment"
        ]

        state.contradiction_score = validation[
            "contradiction"
        ]

        state.neutral_score = validation[
            "neutral"
        ]

        # =====================================================
        # 6. Feature Extraction
        # =====================================================

        state.log("Extracting Features...")

        features = self.extractor.extract(

            query=state.query,

            model_name="combined",

            response=state.synthesized_response,

            retrieved_context=retrieved_context,

            retrieval_result=retrieval_result,

            validation_result=validation,

            generation_result=generation_result

        )

        state.feature_vector = features

        # =====================================================
        # 7. Decision Engine
        # =====================================================

        decision = self.assess_candidate(features, retrieved_context, state.retry_count + 1, state.retrieved_documents, state.selected_responses)

        state.decision = decision["action"]

        state.decision_probability = decision[
            "accept_probability"
        ]

        return (

            state,

            decision,

            validation,

            retrieved_context,

            features

        )
    ###########################################################
    # Run Complete Pipeline
    ###########################################################

    def run(

        self,

        query

    ):

        state = self.create_state(

            query

        )

        ###################################################
        # Retrieve Context ONLY ONCE
        ###################################################

        state.log(

            "Retrieving Context..."

        )

        retrieved_documents = self.retriever.search(

            state.query

        )

        state.retrieved_documents = retrieved_documents

        retrieved_context = self.build_context(

            retrieved_documents

        )

        retrieval_result = self.build_retrieval_result(

            retrieved_documents,

            retrieved_context

        )

        state.retrieval_time = time.time()
        history = []

        while True:

            try:
                state, decision, validation, _, features = asyncio.run(
                    self.execute_once(state, retrieved_context, retrieval_result))
            except NoEligibleSamples as exc:
                previous = history[-1]["fusion"] if history else ""
                state.log(str(exc))
                state.decision = "FLAG"
                state.selected_responses = {}
                decision = {"action": "FLAG", "accepted": False, "reason": "insufficient_eligible_samples",
                            "accept_probability": None, "attempt": state.retry_count + 1}
                history.append({"attempt": state.retry_count + 1, "responses": {}, "selected": {},
                                "fusion": "", "decision": decision, "rejected_samples": state.rejected_samples})
                state.finish()
                return {"status": "FLAGGED", "query": state.query, "response": previous,
                        "decision": decision, "history": history, "validation": {}, "features": {},
                        "retrieved_context": retrieved_context, "execution_time": state.total_time,
                        "logs": state.logs, "summary": state.summary()}

            ###################################################
            # Save Attempt
            ###################################################

            history.append(

                {

                    "attempt":

                        state.retry_count + 1,

                    "responses":

                        state.raw_responses,

                    "rejected_samples": getattr(state, "rejected_samples", {}),

                    "selected":

                        state.selected_responses,

                    "fusion":

                        state.synthesized_response,

                    "retrieved_context":

                        retrieved_context,

                    "validation":

                        validation,

                    "features":

                        features,

                    "decision":

                        decision

                }

            )

            ###################################################
            # ACCEPT
            ###################################################

            if (

                not self.use_decision_engine

                or

                self.decision_engine.should_accept(

                    decision

                )

            ):

                state.finish()

                return {

                    "status": "ACCEPTED" if self.use_decision_engine else "UNASSESSED",

                    "query": state.query,

                    "response": state.synthesized_response,

                    "retrieved_context": retrieved_context,

                    "validation": validation,

                    "features": features,

                    "decision": decision,

                    "history": history,

                    "execution_time": state.total_time,

                    "logs": state.logs,

                    "summary": state.summary()

                }

            ###################################################
            # FLAG
            ###################################################

            if (

                self.use_decision_engine

                and

                self.decision_engine.should_flag(

                    decision

                )

            ):

                state.finish()

                return {

                    "status": "FLAGGED",

                    "query": state.query,

                    "response": state.synthesized_response,

                    "retrieved_context": retrieved_context,

                    "validation": validation,

                    "features": features,

                    "decision": decision,

                    "history": history,

                    "execution_time": state.total_time,

                    "logs": state.logs,

                    "summary": state.summary()

                }

            ###################################################
            # REGENERATE
            ###################################################

            state.feedback = (
                f"Previous candidate: {state.synthesized_response}\n"
                f"Evidence: {retrieved_context[:4000]}\n"
                "Revise the answer using only supportable statements."
            )
            state.retry_count += 1

            state.log(

                f"Regeneration Attempt {state.retry_count}"

            )
