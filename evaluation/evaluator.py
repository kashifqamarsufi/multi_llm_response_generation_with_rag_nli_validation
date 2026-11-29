"""
Universal Evaluator

Can evaluate individual LLMs as well as the complete pipeline
using the same validation and comparison pipeline.
"""

import time

from validation.fact_validator import FactValidator
from feature_engineering.feature_extractor import FeatureExtractor

try:
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.util import cos_sim
except ImportError:  # pragma: no cover - optional dependency
    SentenceTransformer = None
    cos_sim = None


class TruthfulnessLabeler:
    """Lightweight semantic similarity labeler for factuality scoring."""

    def __init__(self, model_name="all-MiniLM-L6-v2", threshold=0.5):
        self.threshold = threshold
        self.model = SentenceTransformer(model_name) if SentenceTransformer is not None else None
        # lightweight fallback when SentenceTransformer isn't available
        try:
            import difflib
            self._seq_matcher = difflib.SequenceMatcher
        except Exception:
            self._seq_matcher = None

    def similarity(self, response, ground_truth):
        if self.model is None or cos_sim is None:
            # fallback: combine sequence ratio with simple token overlap
            if self._seq_matcher is None:
                seq_ratio = 0.0
            else:
                try:
                    seq = self._seq_matcher(None, response or "", ground_truth or "")
                    seq_ratio = float(seq.ratio())
                except Exception:
                    seq_ratio = 0.0

            try:
                import re
                resp_tokens = set(re.findall(r"\w+", (response or "").lower()))
                truth_tokens = set(re.findall(r"\w+", (ground_truth or "").lower()))
                if len(truth_tokens) == 0:
                    overlap = 0.0
                else:
                    overlap = len(resp_tokens & truth_tokens) / float(len(truth_tokens))
            except Exception:
                overlap = 0.0

            return max(seq_ratio, overlap)

        response_embedding = self.model.encode(response, convert_to_tensor=True)
        truth_embedding = self.model.encode(ground_truth, convert_to_tensor=True)
        return float(cos_sim(response_embedding, truth_embedding))

    def assign_label(self, response, ground_truth):
        score = self.similarity(response, ground_truth)
        return {"accepted": 1 if score >= self.threshold else 0, "similarity": score}


class Evaluator:

    def __init__(self, validator=None, extractor=None, labeler=None):
        self.validator = validator or FactValidator()
        self.extractor = extractor or FeatureExtractor()
        self.labeler = labeler or TruthfulnessLabeler()

    def _extract_response(self, payload):
        if isinstance(payload, dict):
            for key in ("response", "answer", "output", "text"):
                if key in payload:
                    return payload[key]
        return payload

    def _get_response(self, system, question, generation_kwargs=None):
        if system is None:
            raise ValueError("A system or generator must be provided")

        if callable(system):
            try:
                if generation_kwargs:
                    return system(question, **generation_kwargs)
                return system(question)
            except TypeError:
                return system(question)

        if hasattr(system, "run"):
            payload = system.run(question)
            return self._extract_response(payload)

        if hasattr(system, "generate"):
            payload = system.generate(question)
            return self._extract_response(payload)

        if hasattr(system, "answer"):
            payload = system.answer(question)
            return self._extract_response(payload)

        raise TypeError("Unsupported system type for evaluation")

    def evaluate(
        self,
        system,
        question,
        retrieved_context,
        reference_answer,
        response=None,
        generation_kwargs=None,
        include_latency=True,
    ):
        start_time = time.perf_counter()

        if response is None:
            response = self._get_response(system, question, generation_kwargs=generation_kwargs)
        else:
            response = self._extract_response(response)

        validation = self.validator.validate(response, retrieved_context)
        model_name = getattr(system, "model_name", None) or getattr(system, "__name__", None) or "unknown"
        retrieval_result = {
            "retrieval_score": 0.0,
            "documents_retrieved": 0,
            "context_length": len(retrieved_context or ""),
        }
        features = self.extractor.extract(
            query=question,
            model_name=model_name,
            response=response,
            retrieved_context=retrieved_context,
            retrieval_result=retrieval_result,
            validation_result=validation,
        )
        label = self.labeler.assign_label(response, reference_answer)

        latency_ms = None
        if include_latency:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 3)

        return {
            "question": question,
            "response": response,
            "reference": reference_answer,
            "validation": validation,
            "features": features,
            "accepted": label["accepted"],
            "reference_similarity": label["similarity"],
            "latency_ms": latency_ms,
        }

    def evaluate_dataset(
        self,
        system,
        dataset,
        retrieval_function,
        include_latency=True,
    ):
        results = []

        for sample in dataset:
            question = sample.get("question", "")
            reference = sample.get("best_answer") or sample.get("reference") or sample.get("answer", "")
            context = retrieval_function(question) if retrieval_function is not None else ""
            result = self.evaluate(
                system,
                question,
                context,
                reference,
                include_latency=include_latency,
            )
            results.append(result)

        return results

    def summarize_results(self, results, system_name):
        if not results:
            return {
                "system": system_name,
                "samples": 0,
                "accepted_count": 0,
                "accepted_rate": 0.0,
                "mean_similarity": 0.0,
                "mean_latency_ms": 0.0,
                "mean_validation_confidence": 0.0,
            }

        accepted_values = [int(result.get("accepted", 0)) for result in results]
        similarity_values = [float(result.get("reference_similarity", 0.0)) for result in results]
        latency_values = [float(result.get("latency_ms", 0.0) or 0.0) for result in results]
        confidence_values = [float(result.get("validation", {}).get("confidence", 0.0)) for result in results]

        return {
            "system": system_name,
            "samples": len(results),
            "accepted_count": sum(accepted_values),
            "accepted_rate": round(sum(accepted_values) / len(results), 4),
            "mean_similarity": round(sum(similarity_values) / len(results), 4),
            "mean_latency_ms": round(sum(latency_values) / len(results), 3),
            "mean_validation_confidence": round(sum(confidence_values) / len(results), 4),
        }

    def evaluate_system(self, system, dataset, retrieval_function, system_name=None, include_latency=True):
        results = self.evaluate_dataset(
            system,
            dataset,
            retrieval_function,
            include_latency=include_latency,
        )
        return self.summarize_results(results, system_name or getattr(system, "__class__", type(system)).__name__)

    def compare_systems(self, systems, dataset, retrieval_function=None, include_latency=True):
        summaries = {}

        for name, system in systems.items():
            summaries[name] = self.evaluate_system(
                system,
                dataset,
                retrieval_function,
                system_name=name,
                include_latency=include_latency,
            )

        return summaries