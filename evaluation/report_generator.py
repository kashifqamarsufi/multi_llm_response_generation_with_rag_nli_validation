"""Create text and JSON benchmark reports for evaluation summaries."""

import json
import os
from typing import Any


class ReportGenerator:

    def __init__(self, output_directory="evaluation/results"):
        self.output_directory = output_directory
        os.makedirs(self.output_directory, exist_ok=True)

    def generate(self, metrics_summary, output_file=None):
        output_file = output_file or os.path.join(self.output_directory, "benchmark_report.txt")

        lines = [
            "Benchmark Report",
            "=" * 60,
            "",
        ]

        for metric in metrics_summary:
            lines.extend(
                [
                    f"System: {metric.get('system', 'Unknown')}",
                    f"Accuracy: {metric.get('accuracy', 0):.3f}",
                    f"Factual Accuracy: {metric.get('accuracy', 0):.3f}",
                    f"Precision: {metric.get('precision', 0):.3f}",
                    f"Recall: {metric.get('recall', 0):.3f}",
                    f"F1: {metric.get('f1_score', 0):.3f}",
                    f"Hallucination Rate: {metric.get('hallucination_rate', 0):.3f}",
                    f"Semantic Similarity: {metric.get('semantic_similarity', 0):.3f}",
                    f"Latency: {metric.get('latency', 0):.3f}s",
                    "",
                ]
            )

        with open(output_file, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines))

        json_path = os.path.join(self.output_directory, "benchmark_report.json")

        def _to_serializable(obj: Any):
            try:
                # numpy arrays have tolist()
                if hasattr(obj, "tolist") and not isinstance(obj, (str, bytes, bytearray)):
                    return obj.tolist()
            except Exception:
                pass

            if isinstance(obj, dict):
                return {k: _to_serializable(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_to_serializable(v) for v in obj]

            try:
                # numpy scalar -> python native
                import numpy as _np

                if isinstance(obj, (_np.generic,)):
                    return obj.item()
            except Exception:
                pass

            return obj

        serializable = _to_serializable(metrics_summary)
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(serializable, handle, indent=2)

        print("\nReport generated successfully")
        print(output_file)
        return output_file, json_path