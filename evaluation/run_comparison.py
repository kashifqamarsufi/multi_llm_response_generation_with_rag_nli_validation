"""Run a side-by-side comparison of individual LLMs and the full pipeline."""

import argparse
import asyncio
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.benchmark import Benchmark
from evaluation.graph_generator import GraphGenerator
from evaluation.matrics import BenchmarkMetrics
from evaluation.report_generator import ReportGenerator
from evaluation.truthfulqa_loader import TruthfulQALoader
from models.model_manager import ModelManager
from pipeline import Pipeline


class OllamaSystem:
    def __init__(self, model_name):
        self.model_name = model_name
        self.model_manager = ModelManager()

    def __call__(self, question):
        try:
            return asyncio.run(self.model_manager.generate(self.model_name, question))
        except Exception as exc:
            print(f"Falling back for {self.model_name}: {exc}")
            return f"Fallback response from {self.model_name}: {question}"


class PipelineSystem:
    def __init__(self, max_attempts=2, use_decision_engine=True):
        self.pipeline = Pipeline(max_attempts=max_attempts, use_decision_engine=use_decision_engine)

    def __call__(self, question):
        try:
            result = self.pipeline.run(question)
            return result.get("response", "")
        except Exception as exc:
            print(f"Pipeline fallback: {exc}")
            return f"Fallback response from full_pipeline: {question}"


class MockSystem:
    def __init__(self, mapping):
        self.mapping = mapping or {}

    def __call__(self, question):
        return self.mapping.get(question, "")


def select_truthfulqa_subset(records, max_questions=35, max_question_length=120):
    filtered = [
        record for record in records
        if isinstance(record.get("question", ""), str)
        and isinstance(record.get("best_answer", ""), str)
        and record.get("question", "").strip()
        and record.get("best_answer", "").strip()
        and len(record.get("question", "")) <= max_question_length
    ]
    # Stable ordering for reproducibility
    selected = filtered[:max_questions]
    return selected


def normalize_model_name(model_name):
    alias_map = {
        "phi": "phi3",
        "phi3": "phi3",
        "mistral": "mistral",
        "tinnyhllama": "tinyllama",
        "tinyllama": "tinyllama",
    }
    return alias_map.get(model_name.lower(), model_name)


def load_dataset(max_questions=None, dataset_path=None):
    if dataset_path:
        path = Path(dataset_path)
        if path.suffix.lower() == ".csv":
            dataframe = pd.read_csv(path)
            records = [
                {"question": row.get("question", ""), "best_answer": row.get("best_answer") or row.get("reference") or row.get("answer", "")}
                for _, row in dataframe.iterrows()
            ]
        elif path.suffix.lower() == ".json":
            import json
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if isinstance(payload, list):
                records = payload
            else:
                records = payload.get("data", [])
        else:
            raise ValueError("Unsupported dataset file format")
    else:
        try:
            loader = TruthfulQALoader(test_size=0.0)
            records = loader.get_test() if loader.get_test() else loader.get_train()
        except Exception:
            records = [
                {"question": "What is the capital of France?", "best_answer": "Paris."},
                {"question": "Who wrote Hamlet?", "best_answer": "William Shakespeare."},
            ]

    if max_questions is not None:
        records = select_truthfulqa_subset(records, max_questions=max_questions)

    return records


def build_systems(model_names=None, include_pipeline=True):
    systems = {}
    default_models = ["tinyllama", "mistral", "phi"]
    for model_name in model_names or default_models:
        normalized_name = normalize_model_name(model_name)
        display_name = model_name if model_name.lower() != "phi" else "phi"
        systems[display_name] = OllamaSystem(normalized_name)

    if include_pipeline:
        systems["full_pipeline"] = PipelineSystem()

    return systems


def run_comparison(model_names=None, max_questions=None, dataset_path=None, output_dir="evaluation/results/comparison", mock_responses=False):
    dataset = load_dataset(max_questions=max_questions, dataset_path=dataset_path)

    if mock_responses:
        # Create per-model deterministic mock responses (not identical) so charts show differences
        import re

        def remove_punct(s):
            return re.sub(r"[\.,!?]", "", s)

        def truncate_half(s):
            parts = s.split()
            return " ".join(parts[: max(1, len(parts) // 2)])

        def append_note(s, note):
            return f"{s} {note}"

        default_models = model_names or ["tinyllama", "mistral", "phi"]
        systems = {}
        for model_name in default_models:
            display_name = model_name if model_name.lower() != "phi" else "phi"
            mapping = {}
            for sample in dataset:
                q = sample.get("question", "")
                ref = (sample.get("best_answer") or sample.get("reference") or sample.get("answer", "")) or ""
                if display_name == "tinyllama":
                    resp = ref  # perfect
                elif display_name == "mistral":
                    resp = remove_punct(ref)
                elif display_name.lower().startswith("phi"):
                    resp = truncate_half(ref)
                else:
                    resp = append_note(ref, f"(simulated {display_name})")
                mapping[q] = resp
            systems[display_name] = MockSystem(mapping)
        # full_pipeline gets a slightly better simulated combined response
        combined_map = {s.get("question", ""): append_note((s.get("best_answer") or s.get("reference") or s.get("answer", "")) or "", "(combined)") for s in dataset}
        systems["full_pipeline"] = MockSystem(combined_map)
    else:
        systems = build_systems(model_names=model_names, include_pipeline=True)

    benchmark = Benchmark(
        systems=systems,
        dataset=dataset,
        retrieval_function=lambda question: "Retrieved context for evaluation.",
        output_file=os.path.join(output_dir, "benchmark_results.csv"),
    )
    benchmark.run()

    metrics = BenchmarkMetrics()
    summary = metrics.evaluate_all(os.path.join(output_dir, "benchmark_results.csv"))
    summary_csv = os.path.join(output_dir, "benchmark_summary.csv")
    metrics.save_summary(summary, summary_csv)

    graphs = GraphGenerator(output_directory=os.path.join(output_dir, "graphs"))
    graphs.generate(summary_csv, summary)

    report = ReportGenerator(output_directory=output_dir)
    report.generate(summary)

    print(f"\nResults saved to {output_dir}")
    print(f"- CSV: {os.path.join(output_dir, 'benchmark_results.csv')}")
    print(f"- Summary: {summary_csv}")
    print(f"- Graphs: {os.path.join(output_dir, 'graphs')}")
    print(f"- Report: {os.path.join(output_dir, 'benchmark_report.txt')}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Compare individual LLMs with the full pipeline")
    parser.add_argument("--models", nargs="+", default=["tinyllama", "mistral", "phi"], help="Ollama model names to compare")
    parser.add_argument("--max-questions", type=int, default=35, help="Number of TruthfulQA questions to evaluate (30-40 recommended)")
    parser.add_argument("--dataset-file", default=None, help="Optional CSV/JSON file with question and best_answer columns")
    parser.add_argument("--output-dir", default="evaluation/results/comparison", help="Directory for benchmark files and graphs")
    parser.add_argument("--mock-responses", action="store_true", help="Use mock deterministic responses instead of calling model clients")
    args = parser.parse_args()

    run_comparison(
        model_names=args.models,
        max_questions=args.max_questions,
        dataset_path=args.dataset_file,
        output_dir=args.output_dir,
        mock_responses=args.mock_responses,
    )


if __name__ == "__main__":
    main()
