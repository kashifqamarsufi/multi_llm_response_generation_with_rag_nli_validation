# Research validation protocol

## Question

Does evidence-grounded verification improve multi-model answer reliability over single-model generation, and at what computational cost?

## Data

The original 500 response rows cover 149 unique questions. The old train/test split shares 33 distinct questions; the old 100-question comparison overlaps training on 86 questions. Retain these files as historical artifacts. Generate new question-grouped splits without overwriting them. The original accepted column is a legacy proxy label, not independent human factuality. Use it only for development; collect independent labels before drawing conclusions. Reserve benchmark questions outside the entire development set, check near-duplicates separately, and freeze the split before tuning.

## Development commands

From the repository root:

```sh
python -m training.dataset_splitter
python -c "from training.train_xgboost import XGBoostTrainer; XGBoostTrainer().train()"
python -m unittest discover -s research_tests
```

The grouped classifier is a development artifact until independently labeled and evaluated. The decision engine now requires this model rather than silently accepting responses when weights are absent.

## Planned experiments

Run TinyLlama, Mistral and Phi-3 separately, then single-model RAG, multi-model consensus, consensus with evidence verification, and the complete learned decision pipeline. Use the same held-out questions, documented model tags/digests, inference configuration, and frozen retrieval snapshots. Record raw outputs, errors, abstentions, model calls and wall-clock latency. No synthetic answers in the benchmark. Score factuality independently of the system decision. Use a validation set for thresholds, never the final benchmark.

Report answer correctness, coverage, error among accepted answers, verification precision/recall/F1, claim support, latency and uncertainty intervals. Keep incomplete annotation and inference failures visible. Do not claim novelty until the literature review is complete.

## Status

Local validation includes a CPU TinyLlama and NLI smoke test, an eight-question generation pilot, grouped proxy calibration, and independently annotated SciFact component comparisons. The full multi-generator comparison and independent review of open-ended answers are pending. See the [experimental report](local_validation.md).
