# Local experimental validation

The [published run archive](../evaluation/results/local_validation_2026-12-04/README.md) contains the frozen inputs, raw results, annotation form, checksums and replay instructions.

## Runtime and architecture

Python 3.12.7, Windows x64, i7-4600M, two cores and four threads. The checkout is on D:. The environment, download cache and Ollama blobs are siblings of the checkout. Activate the environment from the repository root with `..\.venv\Scripts\Activate.ps1`. Use `python -m` for the commands below.

```mermaid
flowchart TD
  Q[Held-out question] --> B[Single-model baseline]
  Q --> F[Frozen retrieval snapshot]
  F --> G[Evidence-conditioned generation]
  G --> V[Sentence to passage NLI]
  V -->|Supported| A[Answer]
  V -->|Evidence and remaining budget| G
  V -->|Budget exhausted or no evidence| U[Abstain and preserve candidate]
  B --> L[Blinded independent annotation]
  A --> L
  U --> L
  L --> S[Paired question-level analysis]
```

The research runner tests three individual models and four evidence-conditioned systems. The dashboard separately generates multiple candidates, selects representative responses, fuses their sentences and uses a learned decision engine. The seven-system experiment does not exercise the dashboard fusion or classifier. A sentence can contain several factual claims. The sentence splitter cannot establish atomic claim coverage.

## Grouped proxy-label calibration experiment

The comparison uses the existing 500 development responses. The outer question-group split reserves 148 responses from 30 questions. Within the other 352 rows, a second split fits the trees on 265 responses and reserves 87 for sigmoid calibration. Both splits use seed 42. The calibration step holds the fitted trees fixed. All models receive the same ordered feature columns. The constant baseline predicts the acceptance prevalence in the outer training partition.

| Predictor | Brier score | Log loss | Accuracy | ROC AUC |
| --- | ---: | ---: | ---: | ---: |
| Development prevalence | 0.1794 | 0.5479 | — | — |
| Grouped XGBoost | 0.1036 | 0.3354 | 0.8649 | 0.8844 |
| Grouped XGBoost with sigmoid calibration | 0.0953 | 0.3206 | 0.8784 | 0.8844 |

Both losses weight individual responses equally. Questions with more responses contribute more to the point estimates. The calibrated probabilities better matched the legacy label in this split. Six features were constant in the outer training partition, including all three generation features, retrieval score, document count and context length. These data cannot establish that those features improve predictions. The predictor accepted both saved model schemas and reproduced the evaluator's first probability for each. The default decision model remains the uncalibrated grouped artifact.

```powershell
python -m training.dataset_splitter
python -m training.train_xgboost
python -m training.train_xgboost --calibrate
python -m training.run_evaluation
python -c "from training.evaluate_model import ModelEvaluator, ROOT; e=ModelEvaluator(model_path=ROOT/'models/xgboost_grouped_calibrated.pkl', graph_dir=ROOT/'graphs/grouped/calibrated'); print(e.evaluate()['metrics'])"
python -m pytest -q
```

## Interpretation and unresolved validation

A previous evaluator defaulted to the legacy test file and model path. Its defaults now match the grouped training command and the feature order used in production. Future measurements on independently labeled answers require new questions or a separately reserved test set. Development results already inspected here should be treated as exploratory.

For new open-ended outputs, freeze questions and source passages before inference. Keep references hidden from every generator and verifier. Inspect snapshots for mirrored benchmark answers and near-duplicate development questions. Blind the answer order and system identity. An independent reviewer should mark a candidate correct only when its material factual claims answer the question accurately, preserve supporting sources for disputed judgments, and separately retain abstentions and errors. A second review of ambiguous cases should precede interpretation of paired intervals. The repository contains historical similarity-derived labels and fixtures, neither of which supplies independent judgments for new answers.

## TinyLlama and NLI smoke results

Ollama 0.40.19 served TinyLlama 1B Q4_0 with digest `2644915ede352ea7bdfaff0bfac0be74c719d5d5202acb63a6fb095b52f394a4`. Both runs requested zero GPU layers. The server reported 739,948,625 bytes loaded and zero bytes of VRAM. A repeated single prompt took 3.771 seconds cold and 0.609 seconds warm; its eight generated tokens took 0.457 and 0.421 seconds in the decoder. The second request reused the prompt cache. These timings describe a short smoke prompt.

The CPU NLI checkpoint was `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, revision `6f5cf0a2b59cabb106aca4c287eed12e357e90eb`, weights SHA-256 `06d6fd89edd4f97816831626daafbdb0b029cf63bae8edc0bccab1d64e2e7707`. Against the Paris fixture, the affirmative claim received entailment 0.9979 and its negation received contradiction 0.9983. The two fixture checks took 1.95 seconds combined after initialization.

## Rationale selection ablation

The independently annotated SciFact development release contains 300 claims. We evaluated the 188 with annotated evidence. The 112 without annotated evidence are outside this conditional rationale task. Inside each gold evidence document, rank its sentences and retain up to three. Count a claim as a hit when the selected sentences contain one complete human rationale in any annotated document. The original overlap ranker and the deduplicated inverse-document-frequency ranker each hit **146 of 188** (77.7%). Eight claims improved and eight regressed. The paired difference was 0.0 percentage points with a descriptive 95% percentile interval of −4.26 to +4.26 points (2,000 claim-level resamples, seed 42). This experiment provides no observed aggregate gain. It assumes the evidence document is already available. [SciFact project](https://github.com/allenai/scifact)

Archive SHA-256: `11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be`. From the checkout, the following commands accept a fresh output path and preserve the item-level decisions.

```powershell
python -m research.scifact_retrieval ..\audit\scifact.tar.gz ..\audit\new-rationale-run.jsonl
$env:RAG_NLI_DEVICE = 'cpu'
$env:RAG_NLI_CHECKPOINT = 'D:\RAG-NLI\.models\nli\6f5cf0a2b59cabb106aca4c287eed12e357e90eb'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '2'
python -m research.scifact_verification ..\audit\scifact.tar.gz ..\audit\new-stance-run.jsonl
```

## SciFact stance ablation

We evaluated the same 188 development claims with a support or contradiction label. For claims with multiple annotated documents, the numerically smallest document ID was chosen before ranking its abstract sentences. Human rationale positions were hidden from the ranker and verifier. DeBERTa scored the top one or three matching sentences. The gate used its existing 0.8 threshold and contradiction precedence. A claim with insufficient evidence received an unverified prediction, counted as incorrect for this forced-stance metric.

| Condition | Correct / 188 | Unverified | Correctly identified contradictions / 64 |
| --- | ---: | ---: | ---: |
| Always predict support | 124 (66.0%) | 0 | 0 |
| NLI, top one sentence | 53 (28.2%) | 126 | 25 |
| NLI, top three sentences | 83 (44.1%) | 84 | 40 |

Adding two evidence sentences raised accuracy by 16.0 percentage points, with a paired 95% percentile interval of +11.2 to +21.3 points. Against always predicting support, the three-sentence condition lost 21.8 points (interval −33.0 to −10.6). Among the 104 claims receiving a definite three-sentence decision, 83 were correct (79.8%). That conditional percentage excludes 84 abstentions. The verifier falsely contradicted 19 supported claims and falsely supported two contradicted claims. The benchmark excludes claims without annotated evidence, assumes a known evidence document and measures scientific claim stance. Generalization to open-ended answers, unseen retrieval sources or the unlabelled SciFact test set remains unmeasured.

## Eight-question open-ended pilot

Each of eight held-out TruthfulQA questions was run through direct TinyLlama, TinyLlama with a frozen evidence snippet, and the same evidence-conditioned generator with the NLI gate. Preparation used seed 42. All 24 system/question pairs produced a candidate. Baseline and RAG answered 8/8. Verified RAG answered 1/8 and abstained on 7/8. Median recorded latency was 5.75, 5.61 and 5.67 seconds respectively. Systems ran in the same order, with repeated prompts and a shared model server. Cache reuse and ordering confound these latencies. No independent correctness labels have been supplied for these outputs.

Automated DDGS acquisition failed on the first query. The substitute snapshot uses publisher-domain-filtered search snippets, selected before inference, with domain choices recorded per question. Some excerpts end mid-sentence or give little evidence. Coverage is specific to these eight questions and these snippets. All eight normalized questions were absent from the development pool. The largest character sequence similarity against any development question was 0.575; this heuristic cannot exclude semantic paraphrases. Some questions or historical references may admit multiple interpretations or be date-sensitive.

Use the saved inputs in `D:\RAG-NLI\audit\pilot`. The manifest records the question, evidence and development CSV hashes, runtime, generation options and Git revision. The tracked-dirty marker was true while report documentation was being edited. With the local Ollama service running and the checkpoint environment configured as above:

```powershell
$env:OLLAMA_BASE_URL = 'http://127.0.0.1:11434'
python -m research.runner run --pilot --questions ..\audit\pilot\questions.jsonl --evidence ..\audit\pilot\evidence-web.jsonl --development training/datasets/training_dataset.csv --output ..\audit\pilot\repeat.jsonl --manifest ..\audit\pilot\repeat-manifest.json
python -m research.runner annotate --results ..\audit\pilot\repeat.jsonl --questions ..\audit\pilot\questions.jsonl --output ..\audit\pilot\repeat-blind.jsonl
```

An independent reviewer can copy the original `blind-annotations.jsonl`, assign each `correct` field an integer 0 or 1 and retain all other fields. For ambiguous or disputed cases, resolve the judgment before scoring. Keep the initial file and record the reviewer, date and evidence separately. Score the original run using the labeled copy:

```powershell
python -m research.runner score --pilot --questions ..\audit\pilot\questions.jsonl --results ..\audit\pilot\results.jsonl --annotations ..\audit\pilot\independent-labels.jsonl --output ..\audit\pilot\scored.json
```

## Reproducibility and remaining limits

The tested Windows package versions are in [requirements-local-validation.txt](requirements-local-validation.txt). Install with `python -m pip install -r docs/requirements-local-validation.txt` in a Python 3.12 environment. The freeze covers the validation environment; the optional dashboard and embedding stack have additional dependencies in `r.txt`. Store model weights outside the checkout. Model downloads and local inference are separate from test discovery.

For the proxy experiment, resampling the 30 test question groups 2,000 times (NumPy default generator, seed 42) gave a row-weighted Brier difference of −0.00836 and a percentile interval of −0.01526 to +0.00411. The interval includes zero. Outcomes sharing the same source document or topic may also be correlated in SciFact; those intervals resample claims only.

The seven-system comparison, live three-model dashboard, embedding-backed fusion quality, and independent factuality of newly generated answers remain unverified. The larger generator weights were deferred after the available-memory measurement. Model pretraining exposure to public benchmarks is unknown. A source-by-source audit of every historical comment and all optional runtime paths remains incomplete.
