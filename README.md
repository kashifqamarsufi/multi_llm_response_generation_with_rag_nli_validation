# RAG–NLI: Multi-LLM Response Verification

**An experimental framework for evidence-grounded LLM evaluation, hallucination detection and selective response acceptance.**

Developed by Kashif Qamar Sufi · [GitHub](https://github.com/kashifqamarsufi)

## Overview

Language models can produce fluent, mutually consistent answers that are factually incorrect. This project investigates whether combining response diversification, evidence retrieval, natural language inference (NLI) and learned decision routing can improve answer reliability without treating model agreement as proof of correctness.

The system generates candidate answers using locally hosted language models, evaluates their consistency, retrieves external evidence, checks factual statements against that evidence and decides whether to accept, regenerate or flag the result for review. A separate experimental runner supports controlled comparisons between individual generators and evidence-conditioned verification strategies.

The central research question is whether evidence-grounded verification improves factual answer yield at an acceptable cost in coverage, model calls and latency. The implementation is functional, but end-to-end factuality improvement remains an open experimental question.

## System architecture

### Multi-model verification pipeline

```mermaid
flowchart TD
    Q[User question] --> R[Retrieve evidence once]
    Q --> G[Generate multiple candidates]
    G --> F[Filter incomplete and echoed responses]
    F --> S[Within-model consistency and selection]
    S --> C{Eligible model groups}
    C -->|Fewer than two| U[Flag insufficient consensus for review]
    C -->|Two or more| M[Cross-model consensus and semantic fusion]
    M --> V[Fact validation and feature extraction]
    R --> V
    V --> X[XGBoost decision engine]
    X -->|Proposed acceptance| E[Sentence evidence and answer relevance gates]
    E -->|Pass| A[Accept]
    E -->|Fail| D{Retry budget remaining?}
    X -->|Regenerate| D
    X -->|Flag or verified disagreement| U
    D -->|Yes| G
    D -->|No| U
```

- **Generation:** TinyLlama, Mistral and Phi-3 run locally through Ollama. The dashboard samples multiple responses per model and excludes candidates with explicit length-limit stops or recognized retry-template echoes.
- **Selection and fusion:** Intra-model self-consistency and cross-model similarity identify representative responses. Sentence Transformers support semantic comparison; a lexical fallback is available. Agreement alone does not establish factuality.
- **Retrieval:** DuckDuckGo search with Wikipedia fallback supports evidence acquisition. The research runner can reuse frozen evidence snapshots to isolate inference behavior from changing search results.
- **Verification:** DeBERTa-v3 NLI estimates entailment and contradiction against relevant passages. Entity and numeric matching provide additional features. Sentence-level checks and a narrow compound-claim splitter support evidence attribution; answer relevance provides a separate acceptance gate.
- **Decision routing:** A question-grouped XGBoost classifier proposes acceptance or regeneration. Unsupported or nonresponsive answers can be rejected, and unresolved cases are flagged. A single eligible generator cannot supply cross-model consensus and is flagged without proxy scoring.
- **Observability:** The Gradio dashboard exposes decisions, acceptance scores when defined, validation outputs, attempt history and similarity visualizations.

### Experimental runner

The runner in `research/` is distinct from the dashboard's semantic-fusion and learned-routing path. It compares direct generation, single-model RAG, single-model verification, adaptive multi-generator verification and fixed-budget verification using matched questions and frozen passages. It records generation failures, abstentions, model calls, raw outputs and latency. Independent correctness labels are required for factuality comparisons.

## Research methodology

The original development dataset contains 500 response records across 149 distinct questions. Historical evaluation splits contained overlapping questions. The revised workflow separates questions by group and preserves the earlier artifacts for traceability. The legacy acceptance label is a development proxy, not human-verified factual correctness.

The scientific stance study uses annotated SciFact claim–document pairs. The latest partition comprises 40 fitting, 16 calibration and 25 held-out claim groups, with document and lexical near-duplicate exclusions. Models are fitted on the training partition and calibrated separately. Frozen manifests, input hashes, model digests, raw predictions and historical regression transcripts are retained for reproducibility.

## Experimental results

The following results are from the published research records, not a claim of production-level accuracy. Each experiment has a different evaluation target.

### SciFact held-out document stance

| Method | Correct / 25 | Accuracy |
| --- | ---: | ---: |
| Always predict support | 22 | 88% |
| Sentence NLI gate (0.8) | 11 | 44% |
| Neighboring-sentence NLI gate (0.8) | 16 | 64% |
| Forced binary window NLI | 22 | 88% |
| Sentence-feature XGBoost | 24 | 96% |
| Calibrated sentence-feature XGBoost | 23 | 92% |

TF-IDF cosine retrieval found an annotated source in the top five for 21/25 claims, compared with 19/25 for term overlap.

The held-out sample is small and imbalanced (22 support, three contradiction). The raw sentence classifier's paired bootstrap interval for improvement over the majority baseline spans 0 to 20 percentage points. The experimental stance classifier is not the dashboard decision model, and these figures do not measure end-to-end generated-answer accuracy.

[Study design, raw records and limitations](docs/credibility_study.md) · [Stance artifacts](evaluation/results/credibility_2026-12/stance/)

### Open-ended generation comparison

Seven experimental systems were evaluated on the same eight pilot questions. The historical experiment produced 56 system/question results and 86 model calls.

| System | Answered / 8 | Model calls |
| --- | ---: | ---: |
| TinyLlama | 8 | 8 |
| Mistral | 8 | 8 |
| Phi-3 | 8 | 8 |
| TinyLlama with RAG | 8 | 8 |
| Single-model verified RAG | 1 | 8 |
| Adaptive verification | 1 | 22 |
| Fixed-budget verification | 1 | 24 |

The verified systems abstained on most questions. Sixty-five of the 86 original calls reached the generation token limit. Answer coverage is not factual accuracy; independent correctness judgments remain outstanding. The seven-arm experiment does not test the dashboard's complete fusion and XGBoost path.

A subsequent baseline repeat reproduced all 56 recorded statuses and 55 of 56 response texts using identical model digests and input hashes, with Ollama 0.40.21 instead of the original 0.40.20. A small paired token-budget experiment found that increasing the cap from 48 to 160 tokens raised median latency from 9.74 to 22.42 seconds and produced normal stops in two of six calls rather than zero of six.

[Comparison and failure analysis](docs/review_23a0296.md) · [Baseline repeat and budget study](docs/credibility_study.md)

### Engineering validation

- A clean environment at implementation revision `3e546e1` recorded 64 passing tests and four passing subtests.
- Two additional regressions cover single-generator consensus and flagging before proxy scoring. The published follow-up transcript records **66 passing tests and four passing subtests**.
- Historical failure transcripts are retained alongside corrected results. Model and input hashes, frozen partitions and raw outputs are archived.

[Latest published full-suite transcript](evaluation/results/credibility_2026-12/controls/single-full-suite.txt) · [Development log](docs/development_log.md)

## Repository structure

| Path | Responsibility |
| --- | --- |
| `pipeline.py` | Dashboard pipeline orchestration and decision routing |
| `models/` | Ollama communication and candidate generation |
| `analysis/`, `synthesis/` | Similarity, self-consistency, selection and fusion |
| `retrieval/` | Evidence acquisition |
| `validation/`, `feature_engineering/` | NLI, entity and numeric checks, decision features |
| `decision_engine/`, `training/` | Grouped classifier training, evaluation and inference |
| `research/` | Controlled inference, benchmark preparation, scoring and audits |
| `research_tests/`, `tests/` | Regression and component tests |
| `ui/` | Gradio dashboard |
| `evaluation/results/` | Historical and revised experimental records |
| `docs/` | Research protocol, environment locks and reproducibility reports |

## Getting started

The actively validated implementation is on `research-validation`; `main` preserves the original implementation. Python 3.12 and a running local Ollama service are recommended. Model weights and generated training artifacts should remain outside version control.

```powershell
git clone --branch research-validation https://github.com/kashifqamarsufi/multi_llm_response_generation_with_rag_nli_validation.git
cd multi_llm_response_generation_with_rag_nli_validation
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r docs/requirements-review.txt

ollama pull tinyllama
ollama pull mistral
ollama pull phi3

$env:OLLAMA_BASE_URL = 'http://127.0.0.1:11434'
$env:OLLAMA_MAX_LOADED_MODELS = '1'
$env:RAG_NLI_DEVICE = 'cpu'

python -m training.dataset_splitter
python -m training.train_xgboost
python -m ui.app
```

For exact experimental reproduction, configure the pinned NLI and answer-relevance checkpoints and use the recorded model digests rather than relying on mutable Ollama tags. See [local validation](docs/local_validation.md) and [checkpoint and environment instructions](docs/review_23a0296.md). The dashboard binds to `0.0.0.0` by default; run on a trusted network and use the URL printed at launch.

Run regression tests from the repository root:

```powershell
python -m pytest -q
```

Some tests require local model checkpoints. Report any skipped tests explicitly and do not equate offline regression success with live inference validation.

## Current limitations and research direction

The next stage is to complete the six-question TruthfulQA qualification and full semantic-fusion comparison, investigate prompt-echo and claim-scope edge cases, improve retrieval adequacy and reduce excessive abstention without compromising acceptance precision. Independent review of the generated responses is required before reporting comparative factuality or hallucination-reduction claims. Larger unseen, class-balanced benchmarks and clean-checkout reproduction are also needed.

The intended outcome is a selective LLM reliability system whose decisions can be traced to evidence and evaluated under reproducible conditions, rather than an unconditional answer generator or a claim that agreement guarantees truth.

## Documentation

- [Research protocol](docs/research_protocol.md)
- [Local experimental validation](docs/local_validation.md)
- [Review and regression analysis](docs/review_23a0296.md)
- [Credibility and recovery study](docs/credibility_study.md)
- [Independent annotation procedure](docs/independent_review.md)
- [Development log](docs/development_log.md)

Benchmark sources: [SciFact](https://github.com/allenai/scifact) and [TruthfulQA](https://github.com/sylinrl/TruthfulQA).
