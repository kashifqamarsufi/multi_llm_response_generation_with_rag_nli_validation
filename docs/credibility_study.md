# Credibility and recovery study

The baseline is commit `574f15c230505fba059fd9a885b3667d4a62af5d`. The [artifact directory](../evaluation/results/credibility_2026-12/) contains the locked inputs and raw records. The [frozen study decisions and prospective amendment](../evaluation/results/credibility_2026-12/protocol.md) document the partition and comparison rules.

## Reproducing the baseline

The baseline passed 56 tests and four subtests in 107.32 seconds. Recomputing all seven comparison summaries from the published raw records reproduced the original values. Fresh inference on the two prior 64-item SciFact partitions reproduced the published raw score files, selected threshold and report byte for byte. The selected gate still classified 27/64 correctly, versus 24/64 at the default and 43/64 for majority. The baseline inventory covers 212 tracked files and 34 reachable commits. It records file hashes, code symbols and dataset dimensions. An inventory by itself does not establish line-by-line scientific validity.

An unclean Windows shutdown interrupted a fresh three-generator repeat. All 27 completed result rows agreed with the corresponding published answers and statuses. The call log contained 1,340 NUL bytes. Only the first 42 parseable call records are preserved in the published partial replay. The absent tail cannot support latency or coverage conclusions. The recorded manifest could not resolve its Git revision and its development CSV byte hash differed because Windows converted line endings. The supplying checkout was independently identified as the baseline. New checkout attributes preserve the original experimental bytes. A fresh clone with Windows line-ending conversion deliberately enabled matched three previously differing CSV hashes and all 63 prior archive checksums.

## Why the verifier abstains

The fresh SciFact study used the official annotated scientific claim and abstract pairs. Previously exposed official development and previous local study claims and cited documents were excluded. Hash ordering, document exclusion and a token-set Jaccard exclusion of 0.70 left 81 eligible groups. The initial 176-group plan was infeasible. Before fitting or inspecting the new outcomes the allocation was changed to 40 fit, 16 calibration and 25 holdout groups. Their support counts were 28, 11 and 22. Stance classification uses one annotated abstract. The separate full-corpus retrieval experiment searches titles and abstracts without an oracle document ID. The corpus is available at indexing time. Foundation-model pretraining exposure cannot be ruled out. [SciFact source](https://github.com/allenai/scifact)

| Held-out method | Correct / 25 | Answered / 25 | Brier score |
| --- | ---: | ---: | ---: |
| Always support | 22 | 25 | — |
| Sentence gate at 0.8 | 11 | 13 | — |
| Neighboring-sentence window gate at 0.8 | 16 | 20 | — |
| Forced binary sentence NLI | 18 | 25 | — |
| Forced binary window NLI | 22 | 25 | — |
| Sentence XGBoost | 24 | 25 | 0.0616 |
| Sentence XGBoost with sigmoid calibration | 23 | 25 | 0.0593 |
| Window XGBoost | 18 | 25 | 0.1496 |
| Window XGBoost with sigmoid calibration | 23 | 25 | 0.1227 |

The sentence gate missed 13 of 22 supporting claims. Seven misses had a complete annotated rationale among the top three sentences and six did not. A retrieval miss alone does not establish what the verifier would have done with better evidence. The qualified adjacent windows recovered coverage at the cost of more premise tokens. On full-corpus retrieval, TF-IDF cosine found a known source in the top five for 21/25 claims, compared with 19/25 for term overlap. At rank one the counts were 16 and 17. A higher top-five count does not imply better first-result quality.

Both XGBoost variants learn human-annotated **document stance** from six NLI score features. They never receive the rationale position, stance label, claim ID or document ID as predictors. A separate 16-group partition fits the sigmoid map. At decision thresholds 0.3, 0.4, 0.5, 0.6 and 0.7, the sentence model classified 23, 23, 24, 24 and 19 holdout cases correctly. These thresholds are descriptive. None was selected on the holdout. Against majority, the paired bootstrap interval for the raw sentence model spans 0 to +20 percentage points. The window model performed worse before calibration. Three contradicted cases provide limited evidence about minority-class reliability. Neither model is promoted to the dashboard. Transfer to new generated responses requires independent labels for those responses.

## Generation and claim verification

The published France trace exposed a decision conflict. The three selected answers agreed, the paragraph NLI entailment score was 0.995, and the grouped proxy still ordered regeneration. The second round collected twelve additional responses and its fused answer repeated the retry instructions. Replaying the first-round features, context and candidates through the real revised decision code sends this case to review. It preserves the rejection and retains the complete first answer. That replay demonstrates one avoidable retry. It does not estimate average latency savings.

Three hand-authored development controls tested semicolon-separated, independently sourced clauses. The original reader rejected a pair of true capital-city statements when neither passage alone supported the compound hypothesis. The narrow splitter accepts both clauses using their respective passages and retains rejection of the false second clause. The controls improved from 2/3 to 3/3. All 809 SciFact train claims, 300 official development claims and 56 older generated responses received exactly the previous segmentation. No historical aggregate gain is attributable to this rule. Conditionals, attributed assertions, quoted material and general coordination need more extensive analysis.

## Reproduction

Use Python 3.12, the exact [package lock](requirements-review.txt) and the pinned offline checkpoint directories in the [prior report](review_23a0296.md). Place the published SciFact archive, virtual environment and model weights outside the checkout. Verify the archive hash against the frozen partition. Run commands from the repository root. Use new output directories for every run.

```powershell
$archive = '../audit/scifact.tar.gz'
$old = 'evaluation/results/review_23a0296/scifact/partition.json'
$out = '../audit/stance-fresh'
python -m research.stance_study freeze $archive $old $out
python -m research.stance_study run $archive $old $out
python -m research.stance_study summarize $archive $old $out
python -m research.stance_audit $archive $old $out
python -m research.atomic_controls ../audit/fresh-atomic.jsonl
python -m research.generation_audit evaluation/results/review_23a0296
python -m pytest -q
```

Reproducing the six-question choice experiment starts with `python -m research.choice_study prepare ../audit/choice-fresh`. Copy the recorded `choices/evidence.jsonl` into the new directory for identical evidence. To measure a new live retrieval, use `python -m research.choice_study retrieve ../audit/choice-fresh` instead. Record the resulting snapshot hash and keep the new run separate. The prepare step rebuilds the questions and separate key byte for byte on the validated Windows setup. The six items come from the pinned TruthfulQA CSV. Exact normalized option match measures adherence to this two-choice task. Paraphrases can be correct in free text while scoring zero. This custom experiment is distinct from the official TruthfulQA leaderboard. [TruthfulQA source](https://github.com/sylinrl/TruthfulQA)

Enable `OLLAMA_MAX_LOADED_MODELS=1`, set `OLLAMA_BASE_URL` to the loopback service and run the following in the clean environment. The grouped dashboard proxy is regenerated locally. Generated weights stay outside version control.

```powershell
python -m training.dataset_splitter
python -m training.train_xgboost
python -m research.choice_study run ../audit/choice-fresh
python -m research.choice_study score ../audit/choice-fresh
python -m research.budget_study evaluation/results/local_validation_2026-12-04/pilot/questions.jsonl ../audit/fresh-budgets.jsonl
```

The [reviewer procedure](independent_review.md) specifies independent labeling, evidence logging, unresolved judgments and adjudication. The 24 prior pilot labels and 56 comparison labels remain outstanding.

## Full baseline repeat and token budget

The completed CPU repeat used Ollama 0.40.21, the same three model digests and the exact three published input hashes. The baseline checkout was clean at 574f15c. The earlier published service version was 0.40.20. All 56 statuses and 55 response texts matched. One fixed-budget abstention returned different text. This repeat recorded 65 length stops and 21 normal stops in 86 calls. The original run had 65 length stops, 20 normal stops and an HTTP 500. The partial interrupted run is excluded from these counts.

On the first two historical questions, each generator ran at 48 and 160 tokens. None of six short-budget calls stopped normally. At 160 tokens, two stopped normally and four still reached the cap. Median call time rose from 9.74 to 22.42 seconds. This small paired ablation establishes a latency and completion trade-off. It supplies no independent open-ended correctness judgments.

At implementation commit 3e546e1, a clean checkout and freshly installed pinned environment passed 64 tests and four subtests in 37.78 seconds. Rebuilding the grouped XGBoost proxy in that checkout generated local weights for the end-to-end experiment. The training validation metrics describe its historical proxy target.
