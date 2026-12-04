# Local validation records · 4 December 2026

The [experimental report](../../../docs/local_validation.md) describes the conditions, results and limitations. The [development log](../../../docs/development_log.md) records failures and subsequent fixes. Raw items retain their run-time identifiers and file bytes. The manifest records the original local checkpoint path.

| Directory | Contents |
| --- | --- |
| [pilot](pilot/) | Eight frozen questions and their references, the evidence snapshot, original run manifest, 24 raw system outputs and the untouched blinded annotation form. The empty first snapshot records the failed DDGS attempt. |
| [smoke](smoke/) | Cold and warm TinyLlama generation, model placement and real NLI fixture output. |
| [scifact](scifact/) | Per-claim rationale retrieval outcomes and stance predictions with evidence-level NLI scores, plus both statistical summaries. |
| [classifier](classifier/) | Grouped proxy-label metrics, split digests, feature importance, confusion matrices and ROC plots. |
| [tests](tests/) | Eight historical regression logs, the original failing baseline, intermediate and final regressions, and the publication-time rerun. |

### Replay from a fresh clone

From the repository root, install the [pinned validation environment](../../../docs/requirements-local-validation.txt) using Python 3.12. Use fresh output paths. To use the original report commands, stage the frozen pilot inputs outside the checkout:

```powershell
$archive = 'evaluation/results/local_validation_2026-12-04'
New-Item -ItemType Directory -Force ../audit/pilot | Out-Null
Copy-Item "$archive/pilot/*" ../audit/pilot
python -m pytest -q
```

To reproduce the SciFact experiments, obtain the [original data archive](https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz) and verify its SHA-256 against the report before running the two SciFact modules. Regenerate grouped training and test CSVs with `python -m training.dataset_splitter` and compare their digests to `classifier/split-sha256.json` on the original Windows configuration. The report identifies the exact Ollama and NLI checkpoints and gives the run and scoring commands.

For independent annotation, distribute only a copy of [the blinded file](pilot/blind-annotations.jsonl). The public raw results reveal system identities, so reviewers should avoid the results and manifest until they have recorded their judgments. All 24 correctness fields were unset at publication.

[SHA256SUMS](SHA256SUMS) covers each payload file. Check from this directory with `sha256sum -c SHA256SUMS` on systems with coreutils. Line endings of the recorded payloads are preserved for digest verification.
