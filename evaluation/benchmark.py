"""Benchmark runner for comparing multiple systems on the same evaluation set."""

import os

import pandas as pd

from evaluation.evaluator import Evaluator


class Benchmark:

    def __init__(
        self,
        systems=None,
        dataset=None,
        retrieval_function=None,
        evaluator=None,
        output_file="evaluation/results/benchmark_results.csv",
        include_latency=True,
    ):
        self.systems = systems or {}
        self.dataset = dataset or []
        self.retrieval_function = retrieval_function
        self.evaluator = evaluator or Evaluator()
        self.output_file = output_file
        self.include_latency = include_latency
        self.rows = []

    def run(self):
        self.rows = []

        for system_name, system in self.systems.items():
            for sample in self.dataset:
                question = sample.get("question", "")
                reference = sample.get("best_answer") or sample.get("reference") or sample.get("answer", "")
                context = self.retrieval_function(question) if self.retrieval_function is not None else ""
                result = self.evaluator.evaluate(
                    system,
                    question,
                    context,
                    reference,
                    include_latency=self.include_latency,
                )
                self.rows.append(
                    {
                        "system": system_name,
                        "question": question,
                        "response": result["response"],
                        "reference": reference,
                        "accepted": result["accepted"],
                        "semantic_similarity": result["reference_similarity"],
                        "latency_ms": result.get("latency_ms"),
                    }
                )

        self.save()
        return self.output_file

    def save(self, output_file=None):
        target_file = output_file or self.output_file
        os.makedirs(os.path.dirname(target_file), exist_ok=True)
        dataframe = pd.DataFrame(self.rows)
        dataframe.to_csv(target_file, index=False)
        return target_file

    def to_dataframe(self):
        return pd.DataFrame(self.rows)