# Review validation archive

The [experimental report](../../../docs/review_23a0296.md) includes the design, results, failure analysis and reproduction commands.

| Files | Contents |
| --- | --- |
| comparison/ | Complete seven-arm CPU run, manifest, per-call telemetry, raw answers, blank blinded annotation template and reconciled summary |
| dashboard/ | Raw pipeline history, observed browser response and decision, and screenshot |
| scifact/ | Partition IDs, threshold selection, item-level calibration and holdout scores, paired intervals |
| first-pass-partial/ | Interrupted 16-row development run using the original relevance check |
| preflight-*.json | Three real Ollama model responses and timings |
| pilot-diagnostics.jsonl | Retrospective engineering diagnoses of the original eight questions |
| live-evidence*.jsonl | Two acquisition snapshots with provider traces and explicit cache use |
| *relevance-controls.jsonl | Diagnostic fixture scores before and after adding span answerability |
| *regressions.txt, full-suite.txt | Historical replay failures and revised test transcripts |
| SHA256SUMS | SHA-256 hashes of all other files in this directory tree |

Run this reconciliation from the repository root. It regenerates the blank annotation template in memory and verifies the saved inputs and the question-by-system coverage.

```powershell
$p = 'evaluation/results/local_validation_2026-12-04/pilot'
python -m research.comparison_audit evaluation/results/review_23a0296/comparison "$p/questions.jsonl" "$p/evidence-web.jsonl" training/datasets/training_dataset.csv
```

Give independent reviewers only a copy of the blinded template and the rubric in the research protocol. Preserve the blank publication copy when collecting labels. Automated acceptance and SciFact stance labels do not supply human correctness labels for these generated answers.
