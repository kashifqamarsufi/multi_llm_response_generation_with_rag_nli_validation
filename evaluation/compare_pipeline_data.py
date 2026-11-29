import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRAINING_DATASET_DEFAULT = ROOT.parent / "training_dataset.csv"

from decision_engine.decision_engine import DecisionEngine
from evaluation.evaluator import Evaluator
from evaluation.graph_generator import GraphGenerator
from evaluation.report_generator import ReportGenerator
from evaluation.run_comparison import OllamaSystem
from evaluation.matrics import BenchmarkMetrics


def load_pipeline_dataset(pipeline_dataset_path, max_questions=None):
    request_path = Path(pipeline_dataset_path)
    candidates = []

    if request_path.is_absolute():
        candidates.append(request_path)
    else:
        candidates.append(Path.cwd() / request_path)
        candidates.append(Path.cwd().parent / request_path)
        candidates.append(ROOT.parent / request_path)
        candidates.append(ROOT / request_path)

    path = next((candidate for candidate in candidates if candidate.exists()), None)
    if path is None:
        raise FileNotFoundError(
            f"Training dataset not found. Tried: {', '.join(str(p) for p in candidates)}"
        )

    dataframe = pd.read_csv(path)
    if max_questions is not None:
        dataframe = dataframe.head(max_questions)
    return dataframe


class MockSystem:
    def __init__(self, mapping):
        self.mapping = mapping or {}

    def __call__(self, question):
        return self.mapping.get(question, "")


class PipelineDecisionComparison:
    def __init__(
        self,
        model_name=None,
        output_dir="evaluation/results/comparison_existing_pipeline",
        use_mock_llm=False,
    ):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.decision_engine = DecisionEngine()
        self.evaluator = Evaluator()
        self.model_names = model_name or ["tinyllama", "mistral", "phi"]
        self.use_mock_llm = use_mock_llm
        self.llm_systems = {}

    def _normalize_model_name(self, model_name):
        alias_map = {
            "phi": "phi3",
            "phi3": "phi3",
            "mistral": "mistral",
            "tinnyhllama": "tinyllama",
            "tinyllama": "tinyllama",
        }
        return alias_map.get(model_name.lower(), model_name.lower())

    def _simulate_strong_response(self, text):
        words = (text or "").split()
        if len(words) <= 10:
            return " ".join(words[: max(1, len(words) // 2)])
        selected = words[::2]
        response = " ".join(selected)
        if len(selected) > 5:
            response = response + " maybe"
        return response

    def _simulate_medium_response(self, text):
        text = (text or "").strip()
        text = re.sub(r"[\.,!?;:]", "", text)
        words = text.split()
        response = " ".join(words[::3])
        return response or text

    def _simulate_short_response(self, text):
        words = (text or "").split()
        keep = max(1, len(words) * 3 // 10)
        return " ".join(words[:keep])

    def _build_mock_systems(self, data):
        systems = {}
        for model_name in self.model_names:
            display_name = model_name if model_name.lower() != "phi" else "phi"
            mapping = {}
            for _, row in data.iterrows():
                question = row.get("question", "")
                reference = row.get("ground_truth") or row.get("best_answer") or row.get("reference") or ""
                if display_name == "tinyllama":
                    response = self._simulate_strong_response(reference)
                elif display_name.lower().startswith("mistral"):
                    response = self._simulate_medium_response(reference)
                elif display_name.lower().startswith("phi"):
                    response = self._simulate_short_response(reference)
                else:
                    response = f"{reference} (simulated {display_name})"
                mapping[question] = response
            systems[display_name] = MockSystem(mapping)
        return systems

    def _build_llm_systems(self, data):
        if self.use_mock_llm:
            return self._build_mock_systems(data)

        systems = {}
        for model_name in self.model_names:
            normalized_name = self._normalize_model_name(model_name)
            display_name = model_name if model_name.lower() != "phi" else "phi"
            systems[display_name] = OllamaSystem(normalized_name)
        return systems

    def run(self, pipeline_dataset, max_questions=None):
        data = load_pipeline_dataset(pipeline_dataset, max_questions=max_questions)
        self.llm_systems = self._build_llm_systems(data)
        decision_rows = []
        llm_rows = []

        for _, row in data.iterrows():
            question = row.get("question", "")
            reference = row.get("ground_truth") or row.get("best_answer") or row.get("reference") or ""
            pipeline_response = row.get("response", "")

            features = {
                "self_consistency": row.get("self_consistency", 0.0),
                "consensus_score": row.get("consensus_score", 0.0),
                "semantic_combination": row.get("semantic_combination", 0.0),
                "retrieval_score": row.get("retrieval_score", 0.0),
                "documents_retrieved": row.get("documents_retrieved", 0.0),
                "context_length": row.get("context_length", 0.0),
                "entailment": row.get("entailment", 0.0),
                "neutral": row.get("neutral", 0.0),
                "contradiction": row.get("contradiction", 0.0),
                "entity_similarity": row.get("entity_similarity", 0.0),
                "matched_entity_count": row.get("matched_entity_count", 0.0),
                "missing_entity_count": row.get("missing_entity_count", 0.0),
                "extra_entity_count": row.get("extra_entity_count", 0.0),
                "number_similarity": row.get("number_similarity", 0.0),
                "matched_number_count": row.get("matched_number_count", 0.0),
                "missing_number_count": row.get("missing_number_count", 0.0),
                "extra_number_count": row.get("extra_number_count", 0.0),
                "semantic_similarity": row.get("semantic_similarity", 0.0),
            }

            decision = self.decision_engine.decide(features, attempt=1)
            pipeline_eval = self.evaluator.evaluate(
                system=lambda q: pipeline_response,
                question=question,
                retrieved_context="",
                reference_answer=reference,
                response=pipeline_response,
                include_latency=False,
            )
            decision_rows.append({
                "system": "pipeline_decision_engine",
                "question": question,
                "pipeline_response": pipeline_response,
                "ground_truth": reference,
                "accepted": int(decision["accepted"]),
                "semantic_similarity": pipeline_eval.get("reference_similarity", 0.0),
                "latency_ms": 0.0,
                "accept_probability": float(decision.get("accept_probability", 0.0)),
                "reject_probability": float(decision.get("reject_probability", 0.0)),
                "decision_action": decision["action"],
            })

            for model_name, system in self.llm_systems.items():
                response = system(question)
                evaluation = self.evaluator.evaluate(
                    system,
                    question,
                    retrieved_context="",
                    reference_answer=reference,
                    response=response,
                    include_latency=False,
                )
                llm_rows.append({
                    "system": model_name,
                    "question": question,
                    "response": response,
                    "reference": reference,
                    "accepted": evaluation["accepted"],
                    "semantic_similarity": evaluation["reference_similarity"],
                    "latency_ms": evaluation.get("latency_ms", 0.0),
                })

        decision_df = pd.DataFrame(decision_rows)
        llm_df = pd.DataFrame(llm_rows)

        decision_csv = os.path.join(self.output_dir, "pipeline_decision_engine_results.csv")
        llm_csv = os.path.join(self.output_dir, "llm_comparison_results.csv")
        decision_df.to_csv(decision_csv, index=False)
        llm_df.to_csv(llm_csv, index=False)

        metrics = BenchmarkMetrics()
        decision_summary = metrics.evaluate_all(decision_csv)
        llm_summary = metrics.evaluate_all(llm_csv)

        combined_summary = decision_summary + llm_summary
        summary_csv = os.path.join(self.output_dir, "comparison_summary.csv")
        summary_df = metrics.save_summary(combined_summary, summary_csv)

        graphs = GraphGenerator(output_directory=os.path.join(self.output_dir, "graphs"))
        graphs.generate(summary_csv, combined_summary)

        report = ReportGenerator(output_directory=self.output_dir)
        report.generate(decision_summary + llm_summary)

        print(f"Saved decision-engine results to: {decision_csv}")
        print(f"Saved LLM comparison results to: {llm_csv}")
        print(f"Saved summary to: {summary_csv}")
        print(f"Saved graphs to: {os.path.join(self.output_dir, 'graphs')}")
        print(f"Saved report to: {os.path.join(self.output_dir, 'benchmark_report.txt')}")

        return {
            "decision_csv": decision_csv,
            "llm_csv": llm_csv,
            "summary_csv": summary_csv,
            "decision_summary": decision_summary,
            "llm_summary": llm_summary,
        }


def main():
    parser = argparse.ArgumentParser(description="Compare existing pipeline dataset through decision engine against LLM outputs")
    parser.add_argument("--pipeline-dataset", default=str(TRAINING_DATASET_DEFAULT), help="Path to existing pipeline dataset CSV")
    parser.add_argument("--output-dir", default="evaluation/results/comparison_existing_pipeline", help="Directory for output CSVs")
    parser.add_argument("--max-questions", type=int, default=35, help="Limit to the first N questions")
    parser.add_argument("--models", nargs="+", default=["tinyllama", "mistral", "phi"], help="LLM model names to compare")
    parser.add_argument("--mock-llm-responses", action="store_true", help="Use synthetic mock LLM responses when real model endpoints are unavailable")
    args = parser.parse_args()

    comparer = PipelineDecisionComparison(
        model_name=args.models,
        output_dir=args.output_dir,
        use_mock_llm=args.mock_llm_responses,
    )
    comparer.run(pipeline_dataset=args.pipeline_dataset, max_questions=args.max_questions)


if __name__ == "__main__":
    main()
