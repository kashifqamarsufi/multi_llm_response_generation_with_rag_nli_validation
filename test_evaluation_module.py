import pytest

from evaluation.evaluator import Evaluator


class DummyValidator:
    def validate(self, response, retrieved_context):
        return {
            "prediction": "entailment",
            "confidence": 0.9,
            "entailment": 0.9,
            "neutral": 0.05,
            "contradiction": 0.05,
            "entity_similarity": 0.8,
            "matched_entities": 1,
            "missing_entities": 0,
            "extra_entities": 0,
            "number_similarity": 0.7,
            "matched_numbers": 1,
            "missing_numbers": 0,
            "extra_numbers": 0,
            "semantic_similarity": 0.88,
        }


class DummyExtractor:
    def extract(self, *, validation_result, **inputs):
        return {"validation_score": validation_result["confidence"]}


class DummyLabeler:
    def assign_label(self, response, reference_answer):
        return {"accepted": 1, "similarity": 0.95}


def test_compare_systems_returns_summary_for_multiple_systems():
    evaluator = Evaluator(validator=DummyValidator(), extractor=DummyExtractor(), labeler=DummyLabeler())

    dataset = [{"question": "What is AI?", "best_answer": "Artificial intelligence."}]
    systems = {
        "single_llm": lambda question: f"answer for {question}",
        "full_pipeline": lambda question: f"pipeline answer for {question}",
    }

    summary = evaluator.compare_systems(
        systems,
        dataset,
        retrieval_function=lambda question: "context",
        include_latency=False,
    )

    assert set(summary.keys()) == {"single_llm", "full_pipeline"}
    assert summary["single_llm"]["samples"] == 1
    assert summary["single_llm"]["accepted_rate"] == 1.0
    assert summary["single_llm"]["mean_similarity"] == 0.95
