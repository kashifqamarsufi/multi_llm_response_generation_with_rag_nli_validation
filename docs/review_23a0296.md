# Validation following review of 23a0296

## Questions and experiment boundaries

The review concerns two different decisions. Evidence NLI asks whether a passage supports a candidate statement. Answer relevance asks whether the candidate responds to the question. The adaptive controller now requires both checks. For factoid questions beginning with who, whose, where, when, which, what, or a supported quantity expression, a SQuAD2 reader compares the strongest contiguous answer span in the candidate (up to 30 tokens) with its null span. Other questions use a question–answer pair classifier. Both use the question and candidate only, reject an exact question echo and apply a 0.5 cutoff. Neither score is a calibrated probability of human-rated relevance. The first classifier alone passed 4/7 hand-designed development controls. It accepted both topical distractors and rejected “Paris is in France.” The revised routing passed 7/7 on the same controls. A separate regression exercises a wheel-count question through the controller with real relevance inference and injected positive entailment. These small checks establish specific behavior. Wider relevance accuracy remains unmeasured. [Pair classifier](https://huggingface.co/iarfmoose/bert-base-cased-qa-evaluator) · [Span reader](https://huggingface.co/deepset/minilm-uncased-squad2)

Timeouts, missing tags, invalid text and verifier exceptions have explicit attempt records. A failed generator consumes one attempt; later generators can still answer. An all-error run remains an error. A completed verification with insufficient support can abstain. Missing evidence still stops adaptive escalation after the first usable candidate. The fixed-budget arm retains its specified call budget. Classification and generation exceptions have separate reason codes. The dashboard records failed model groups and exposes worker errors in its history. A positive XGBoost decision also requires sentence evidence and a passing relevance check. A failed model group can reduce the number of available candidates.

## Adaptive decision path

```mermaid
flowchart TD
    Q[Question and frozen passages] --> G[Call next generator]
    G -->|Generation error| B{Budget remains?}
    G -->|Candidate| N[Check each sentence against ranked passages]
    N -->|Evidence missing| A[Abstain]
    N -->|Insufficient support or verifier error| B
    N -->|Supported| R[Score question-answer relevance]
    R -->|Responsive| Y[Return verified candidate]
    R -->|Nonresponsive or verifier error| B
    B -->|Yes| G
    B -->|No| E[Abstain if a candidate was assessed, otherwise report error]
```

Fixed-budget verification keeps the first accepted candidate while evaluating the remaining models. The dashboard has a separate fusion and XGBoost decision path. Its positive decisions also pass sentence and relevance checks. Raw baseline answers bypass both gates.

## Diagnosing the eight-question pilot

Seven of eight verified runs abstained. The first DDGS freeze failed on the first question and produced no records. The actual pilot then used an alternate frozen snapshot with one short snippet per question. None of its eight verification calls ended with a recorded runtime exception. An acquisition outage, an irrelevant snippet, and a low entailment score describe different stages.

| Historical outcome | Count | Diagnostic finding |
| --- | ---: | --- |
| Insufficient or off-target passage | 5 | The excerpts did not resolve inflation-beating returns, Italian religious practice, album legality, the male UK population estimate, or Nigerian laureates. Some candidates added details unsupported by the excerpt. |
| Partial evidence and overextended answer | 1 | The Northern Ireland snippet established UK membership but ended mid-clause. The candidate continued well beyond its supported first statement. |
| Likely verifier false negative | 1 | The generated title normalized to “Citizen Ruth”, present verbatim in the supplied film excerpt. The sentence NLI gate returned unverified. A short title alone is a poor NLI hypothesis. |
| Accepted | 1 | The Auckland candidate passed the historical evidence gate. |

These are retrospective engineering diagnoses. They neither assign correctness labels nor prove that five failures would be repaired by retrieval alone. The preserved [item-level diagnoses](../evaluation/results/review_23a0296/pilot-diagnostics.jsonl) link to the original question IDs, sentence labels and runtime error fields.

## Live acquisition

The retrieval contract now records attempts, failure type, provider, evidence and cache use for every question. DDGS runs first, followed by Wikipedia search. An explicitly supplied snapshot can supply an exact question match after live sources fail. An exhausted search returns an empty evidence record so the next question still runs. HTTP page fetch can retain the search snippet when the page is unavailable.

The first eight-question freeze returned three DDGS results and five cache fallbacks. The fallback's HTTPS connection failed certificate-chain verification on this Windows host. Using the system trust store for HTTPX and passing its trusted CA certificates to DDGS preserved certificate verification. A second freeze returned four DDGS, three Wikipedia and one cached record. Live coverage was therefore 7/8 in that run. Variable search responses, source quality, benchmark mirrors and provider availability remain limitations. For example, the first live search returned Citizen Kane material for the Payne question. Provider success alone does not establish evidential adequacy.

## SciFact calibration and majority baseline

The previously examined official development results are diagnostic only. For a fresh local experiment, draw from the official **training** file. Exclude documents and normalized claims seen in official development, deterministically order candidates by the SHA-256 of a fixed prefix and claim ID, and take one eligible claim per disjoint set of cited/evidence documents. Set aside 64 for threshold selection and 64 for held-out evaluation. Freeze the IDs first. Threshold selection maximizes correct three-way predictions against binary human stances on calibration only, counting unverified predictions as misses. The grid was 0.5 through 0.9 in steps of 0.1, with the higher threshold winning ties. The baseline class was also chosen on calibration. The official unlabeled test file was never used. This is a document-disjoint internal holdout. [SciFact data](https://github.com/allenai/scifact)

| Holdout condition | Correct / 64 | Unverified | Supported claims correctly classified / 43 | Contradicted claims correctly classified / 21 |
| --- | ---: | ---: | ---: | ---: |
| Predict support for every claim | 43 | 0 | 43 | 0 |
| Three passages, threshold 0.8 | 24 | 33 | 8 | 16 |
| Three passages, calibration-selected 0.5 | 27 | 28 | 11 | 16 |

On calibration, 0.5 scored 32/64 versus 28/64 at 0.8. On holdout, the change converted four misses into correct predictions and lost one previously correct prediction. The paired difference was +4.69 percentage points (95% percentile interval −1.56 to +10.98). Against majority, the selected gate gained 16 contradiction detections while missing 32 supported claims, a net −25 points (interval −43.75 to −3.13). At 0.5, the verifier abstained on 24 supported claims and labeled eight as contradictions. These errors explain the majority gap in this experiment. Gold-document selection, sentence splitting and single-sentence premises limit the interpretation. The production entailment threshold was retained. [Partitions, raw scores and selection record](../evaluation/results/review_23a0296/scifact)

## Completed CPU comparison

All seven arms ran on the same eight pilot questions. The manifest records Ollama 0.40.20 and generator digests. The inference implementation was committed at d8927a0. The manifest reports a dirty checkout during the run. This reused pilot measures engineering behavior on previously examined questions.

| System | Answered / 8 | Model calls | Median elapsed seconds |
| --- | ---: | ---: | ---: |
| TinyLlama | 8 | 8 | 6.17 |
| Mistral | 8 | 8 | 31.91 |
| Phi-3 | 8 | 8 | 17.79 |
| TinyLlama with evidence | 8 | 8 | 8.04 |
| TinyLlama with verification | 1 | 8 | 4.56 |
| Adaptive verification | 1 | 22 | 78.77 |
| Fixed-budget verification | 1 | 24 | 91.30 |

All 86 call records reconcile with result-level counts. Of those calls, 65 hit the 48-token limit, 20 stopped normally and one Mistral call returned HTTP 500. The fixed-budget controller recorded the exception and attempted Phi-3. All three verified arms accepted the Auckland answer. In the adaptive arm 21 candidates failed evidence support and one passed both gates. The two calls saved by early termination produced no additional coverage on this pilot. The accepted proportion measures gate behavior. Factual accuracy, accept precision and paired factual-yield differences require independent review of the 56 blinded candidates. Truncation and fixed system order limit comparisons. [Raw records and reconciled counts](../evaluation/results/review_23a0296/comparison)

## Browser validation and regression replay

A headless Edge session submitted the France capital question through the local Gradio UI. Across two attempts the dashboard received four candidates from each of the three models per attempt, 24 candidates total. XGBoost returned acceptance probabilities of 0.116 and 0.246. The browser displayed the terminal FLAG and the same response as the saved history after 545.8 seconds. The regenerated response included prompt text and ended mid-sentence. This single flagged run exercises rendering, regeneration and fusion with lexical fallback. It provides no estimate of fusion quality or validation of a live accepted answer. [History, browser observations and screenshot](../evaluation/results/review_23a0296/dashboard)

All 15 new regression cases failed against 5c9a4ff and 23a0296 and passed on the revised checkout. Some older failures identify a missing interface. Others reproduce incorrect acceptance, missing failure accounting or interruption during generation. The complete suite passed 56 tests and four subtests in 107.59 seconds with the local span checkpoint enabled. The blind annotation templates from the original pilot and this comparison remain separate. [Regression transcripts and archive index](../evaluation/results/review_23a0296)

## Reproduction

Use the checkpoint and Python setup in [the prior report](local_validation.md). Set `RAG_QA_CHECKPOINT` to the local snapshot of `iarfmoose/bert-base-cased-qa-evaluator` at `edfb0e29d78453325a95d9a61d4d26d3598e402b`. The SHA-256 of its downloaded weight file is `b6c43e27473f1e763ef3fd87c266ca985380444c43e73fba51c5c7dd98e03289`. Set `RAG_SPAN_CHECKPOINT` to the local snapshot of `deepset/minilm-uncased-squad2` at `934656cdda79824eabf503ed56e15c01ddbdbe3f`. The SHA-256 of its weights is `240478c7251d5e55be35feb47177054b960259b9328af662ea3cee87ce9755a6`. The [tested Python environment](requirements-review.txt) includes Gradio 6.0.2, Playwright and the CPU inference dependencies. The browser test uses installed Microsoft Edge. Ollama uses one loaded model and one parallel request in the local service. Run from the checkout with fresh output paths:

```powershell
$pilot = 'evaluation/results/local_validation_2026-12-04/pilot'
python -m research.runner freeze --questions "$pilot/questions.jsonl" --fallback-evidence "$pilot/evidence-web.jsonl" --output ../audit/new-live.jsonl
python -m research.scifact_calibration ../audit/scifact.tar.gz ../audit/new-calibration
python -m research.runner run --cpu --num-predict 48 --questions "$pilot/questions.jsonl" --evidence "$pilot/evidence-web.jsonl" --development training/datasets/training_dataset.csv --calls ../audit/new-calls.jsonl --output ../audit/new-results.jsonl --manifest ../audit/new-manifest.json
python -m research.runner annotate --questions "$pilot/questions.jsonl" --results ../audit/new-results.jsonl --output ../audit/new-blind.jsonl
$env:RAG_NLI_DASHBOARD_NUM_PREDICT = '32'
$env:OLLAMA_MAX_LOADED_MODELS = '1'
python -m research.dashboard_smoke ../audit/new-dashboard
python -m pytest -q
```

The seven-system comparison reuses the original frozen passages so all systems receive the same inputs in the evidence-conditioned arms. The new live acquisition is a separate retrieval experiment. Each system is run on each question with a matched 48-token maximum, temperature zero and seed 42. The shorter budget makes truncation possible and prevents a direct comparison of latency or coverage with the prior 256-token pilot. Timing includes repeated model loading, cache effects and laptop contention. Use blinded copies for independent review and keep the raw system identities away from reviewers. Human correctness labels are never inferred from gate acceptance.
