"""
Pipeline State

This module maintains the complete state of the pipeline.
Every module reads from and writes to this object.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any
import time


@dataclass
class PipelineState:

    # =====================================================
    # Query
    # =====================================================

    query: str = ""

    # =====================================================
    # Generation
    # =====================================================

    raw_responses: Dict[str, List[str]] = field(
        default_factory=dict
    )

    rejected_samples: Dict[str, List[Dict[str, str]]] = field(default_factory=dict)

    generation_time: float = 0.0

    # =====================================================
    # Similarity
    # =====================================================

    similarity_matrices: Dict[str, Any] = field(
        default_factory=dict
    )

    similarity_scores: Dict[str, List[float]] = field(
        default_factory=dict
    )

    inter_model_similarity = None

    similarity_time: float = 0.0

    # =====================================================
    # Self Consistency
    # =====================================================

    self_consistency_scores: Dict[str, float] = field(
        default_factory=dict
    )

    self_consistency_time: float = 0.0

    # =====================================================
    # Response Selection
    # =====================================================

    selected_responses: Dict[str, str] = field(
        default_factory=dict
    )

    selected_response_scores: Dict[str, float] = field(
        default_factory=dict
    )

    selection_time: float = 0.0

    # =====================================================
    # Semantic Synthesis
    # =====================================================

    synthesized_response: str = ""

    synthesis_time: float = 0.0

    # =====================================================
    # Retrieval (RAG)
    # =====================================================

    retrieved_documents: List[Any] = field(
        default_factory=list
    )

    retrieval_confidence: float = 0.0

    retrieval_time: float = 0.0

    # =====================================================
    # NLI
    # =====================================================

    entailment_score: float = 0.0

    contradiction_score: float = 0.0

    neutral_score: float = 0.0

    nli_time: float = 0.0

    # =====================================================
    # REBEL
    # =====================================================

    response_graph = None

    evidence_graph = None

    relation_match_score: float = 0.0

    missing_relations: List[Any] = field(
        default_factory=list
    )

    conflicting_relations: List[Any] = field(
        default_factory=list
    )

    rebel_time: float = 0.0

    # =====================================================
    # Feature Vector
    # =====================================================

    feature_vector: List[float] = field(
        default_factory=list
    )

    # =====================================================
    # XGBoost
    # =====================================================

    decision: str = ""

    decision_probability: float | None = None

    decision_time: float = 0.0

    # =====================================================
    # Feedback
    # =====================================================

    feedback: str = ""

    retry_count: int = 0

    # =====================================================
    # Graphs
    # =====================================================

    graph_paths: Dict[str, str] = field(
        default_factory=dict
    )

    # =====================================================
    # Logs
    # =====================================================

    logs: List[str] = field(
        default_factory=list
    )

    # =====================================================
    # Timing
    # =====================================================

    total_time: float = 0.0

    start_time: float = field(
        default_factory=time.time
    )

    # =====================================================
    # Methods
    # =====================================================

    def log(self, message: str):
        """
        Store pipeline log messages.
        """

        timestamp = time.strftime("%H:%M:%S")

        self.logs.append(
            f"[{timestamp}] {message}"
        )

    def finish(self):
        """
        Calculate total execution time.
        """

        self.total_time = (
            time.time() - self.start_time
        )

    def summary(self):
        """
        Returns a lightweight summary of the pipeline.
        """

        return {

            "Query":
                self.query,

            "Models":
                list(self.raw_responses.keys()),

            "Selected":
                list(self.selected_responses.keys()),

            "Decision":
                self.decision,

            "Retries":
                self.retry_count,

            "Execution Time":
                round(self.total_time, 2)
        }

    def reset(self):
        """
        Reset state for a new query.
        """

        self.__dict__.update(
            PipelineState().__dict__
        )