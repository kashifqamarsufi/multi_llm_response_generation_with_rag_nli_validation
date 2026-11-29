"""
Benchmark Runner

Runs the complete benchmark pipeline.

Flow

TruthfulQA
      ↓
Benchmark
      ↓
Metrics
      ↓
Graphs
      ↓
Reports
"""

import asyncio
import os

from datasets import load_dataset

from evaluation.benchmark import Benchmark
from evaluation.matrics import BenchmarkMetrics
from evaluation.graph_generator import GraphGenerator
from evaluation.report_generator import ReportGenerator


class BenchmarkRunner:

    def __init__(

        self,

        split="validation",

        max_questions=None,
        systems=None,
        retrieval_function=None,
        output_file="evaluation/results/benchmark_results.csv",

    ):

        self.split = split

        self.max_questions = max_questions

        self.systems = systems or {}

        self.retrieval_function = retrieval_function

        self.output_file = output_file

        self.metrics = BenchmarkMetrics()

        self.graphs = GraphGenerator()

        self.reports = ReportGenerator()

    ##########################################################

    def load_truthfulqa(self):

        print()

        print("=" * 70)

        print("Loading TruthfulQA")

        print("=" * 70)

        dataset = load_dataset(

            "truthful_qa",

            "generation"

        )[self.split]

        samples = []

        for sample in dataset:
            samples.append(
                {
                    "question": sample["question"],
                    "best_answer": sample["best_answer"],
                }
            )

            if (

                self.max_questions is not None

                and

                len(samples) >= self.max_questions

            ):

                break

        print(

            f"Loaded {len(samples)} questions."

        )

        return samples

    ##########################################################

    async def benchmark(self):

        dataset = self.load_truthfulqa()

        benchmark = Benchmark(

            systems=self.systems,

            dataset=dataset,

            retrieval_function=self.retrieval_function,

            output_file=self.output_file,

        )

        print()

        print("=" * 70)

        print("Running Benchmark")

        print("=" * 70)

        await benchmark.run()

        benchmark.save()

        return benchmark.output_file

    ##########################################################

    async def run(self):

        benchmark_csv = await self.benchmark()

        print()

        print("=" * 70)

        print("Computing Metrics")

        print("=" * 70)

        summary = self.metrics.evaluate_all(

            benchmark_csv

        )

        summary_csv = os.path.join(

            "evaluation",

            "results",

            "benchmark_summary.csv"

        )

        self.metrics.save_summary(

            summary,

            summary_csv

        )

        print()

        print("=" * 70)

        print("Generating Graphs")

        print("=" * 70)

        self.graphs.generate(

            summary_csv,

            summary

        )

        print()

        print("=" * 70)

        print("Generating Reports")

        print("=" * 70)

        self.reports.generate(

            summary

        )

        print()

        print("=" * 70)

        print("BENCHMARK COMPLETED")

        print("=" * 70)

        print()

        print("Generated Files")

        print("----------------")

        print(benchmark_csv)

        print(summary_csv)

        print("evaluation/results/graphs/")

        print("evaluation/results/benchmark_report.txt")

        print("evaluation/results/benchmark_summary.json")


##############################################################

def main():

    runner = BenchmarkRunner(

        split="validation",

        max_questions=None,
        systems={},

    )

    asyncio.run(

        runner.run()

    )


##############################################################

if __name__ == "__main__":

    main()