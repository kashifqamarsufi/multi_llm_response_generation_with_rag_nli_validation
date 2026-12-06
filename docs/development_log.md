# Local validation log

## 4 December 2026 — Baseline

The development checkout started at `5c9a4ff`. GitHub compare and local Git history both place eight commits after `origin/main` at `1833046`. The working directory is `D:\RAG-NLI\project`. The sibling directories hold the Python environment, weights, caches and historical test snapshots.

| Check | Observation |
| --- | --- |
| PowerShell command lookup, `py -0p`, `py -3.12 --version` | Host Anaconda Python 3.12.7. The initial bundled Git executable failed with a Windows file-read error. |
| `Get-PSDrive D` and CIM processor, memory and video inventory | Initially 90.7 GiB free. Two physical cores, four logical processors, 15.88 GiB installed RAM, Intel HD 4600 and GeForce GT 730M. |
| `py -3.12 -m venv D:\RAG-NLI\.venv` | Created the isolated environment. WinGet installed Git for Windows. A Dulwich clone obtained the complete history while installation ran. |
| Git status and blob comparison | Restored line endings altered by the clone client to their committed bytes. Refreshed the index and confirmed an empty tracked diff. |
| `python -m unittest discover -s research_tests -v` | Initial environment passed 26 checks. Import of the integrity test module failed because pandas was absent. |
| CSV audit with `csv.DictReader` and `research.benchmark.key` | 500 development rows, 149 unique questions. The 400/100 legacy row split shares 33 questions. Of 100 legacy comparison questions, 86 appear in the training partition and 100 appear in the full development pool. |

The historical comparison cannot estimate generalization to unseen questions. Normalized exact-text matching also leaves paraphrases and benchmark content reproduced by retrieval as potential leakage paths.

## Test replay and changes

Replayed each commit from an independent `git archive --format=zip <revision>` snapshot outside the checkout. Ran `python -m unittest discover -s research_tests` inside each snapshot after installing dependencies. All checks passed.

| Revision | Checks | Subject |
| --- | ---: | --- |
| 0012855 | 3 | Grouped split and decision-model schema |
| f06aded | 9 | Independent labels and sentence checks |
| e2d0f26 | 13 | Model escalation |
| 9087062 | 16 | Frozen manifests and annotation workflow |
| 41695d8 | 18 | Probability bounds and question IDs |
| 671a947 | 22 | Paired comparisons and annotation IDs |
| ec3cfad | 26 | Runtime provenance and cost metrics |
| 5c9a4ff | 29 | Generation and NLI smoke fixtures |

The repository-wide baseline `python -m pytest -q --continue-on-collection-errors` produced 30 passes, two failures and seven collection errors. Causes included missing graph or vector dependencies, an obsolete logger import, a missing historical dashboard reader, an evaluator fixture with an outdated feature-extraction signature and a model demo that prompted for keyboard input during import. Six files under `test/` are empty. Interactive demonstration programs are separate from automated assertions.

Regression runs after the NLI fixture change, annotation-integrity change and fusion change passed 30, 31 and 32 research tests respectively. The calibration and retrieval changes also passed the 32-test suite. With the legacy fixes, repository-wide pytest passed 38 tests plus four subtests. This checks code paths; live inference and comparison results are recorded separately.

* The negative NLI smoke fixture now requires a contradiction. Neutral output previously passed.
* Scoring rejects edits to displayed question, answer or reference text and mismatches against the question manifest.
* Fusion preserves short answers and associates each retained sentence with its source model after deduplication.
* Passage selection handles identical passages once and weights rarer terms more heavily. With empty evidence the adaptive system preserves one candidate for annotation and abstains; the fixed-budget control spends its full budget.
* The grouped evaluator uses the same feature schema and model directory as inference. Sigmoid calibration has a separate artifact, and held-out evaluation reports Brier score and log loss.
* An AST import audit parsed 101 tracked Python files at this stage and found no unresolved absolute project-module import in that scan. It did not exercise optional backends.

Full test stdout and run artifacts are under `D:\RAG-NLI\audit`. Dependency versions for the tested environment accompany this report. Commits use a local Codex identity. Existing historical weights and CSVs remain in the original history.

## Hardware and data acquisition

WinGet installed Git 2.56.1 and Ollama 0.40.19. The Ollama user setting points to `D:\RAG-NLI\.models\ollama`. A loopback-only benchmark server loaded TinyLlama. The local server reported 2.9 GiB available RAM at startup. Cold/warm client timings were 3.771/0.609 seconds. Both returned the same correct seven-word answer. The server reported eight generated tokens and zero bytes of VRAM. The separate pinned NLI fixture correctly distinguished the affirmative and negated Paris claims.

The pilot used `research.runner prepare --count 8` with the repository's TruthfulQA source and the full 500-row development file. The default DDGS backend failed on its first question with “No results found”; the original zero-length snapshot was retained as failure evidence. A separate exploratory snapshot used each question and manually selected publisher domains, retaining up to 24 words of the first matching web search snippet. Passages can be truncated or irrelevant. This is an acquisition substitution and limits external validity. Search selection preceded generation. Historical and final benchmark results should not be pooled with this pilot.

## Final CPU runs and regressions

* Installed the pinned verifier outside the checkout. The first real pilot exposed a cardinality check that rejected a one-model run. Fixed the check, added a regression for all three pilot system names, and reran the command against fresh outputs. The eight-question run completed all 24 conditions. The blinded file contains 24 outstanding labels.
* Ran `python -m research.scifact_retrieval` and `python -m research.scifact_verification` on the SciFact archive. Item-level files and both JSON summaries are in the audit directory. Checked all 188 unique stance IDs and reconciled the support, contradiction and unverified counts against the summary.
* The asynchronous fallback client now offloads blocking HTTP to a worker and validates generation text. The dashboard pipeline flags missing evidence or unavailable NLI and reports unassessed output when scoring is disabled. Regeneration now includes the previous candidate and frozen evidence. The three-model dashboard path still requires a live integration run.
* Ran `python -m pip check` successfully. The final repository-wide `python -m pytest -q` run passed 41 tests and four subtests in 28.20 seconds. The paired Brier interval, SciFact outcomes, full commands and pilot limitations are in [the validation report](local_validation.md).

## Publication verification

A fresh offline pytest run passed 41 tests and four subtests in 24.19 seconds. The pilot input hashes matched the recorded run manifest, and regenerating the blinded candidates reproduced all 24 records. The [publication archive](../evaluation/results/local_validation_2026-12-04/README.md) contains the individual artifacts and their checksums.

## Review of 23a0296, 4 December 2026

* Replayed the regression module in archived copies of 5c9a4ff and 23a0296. Kept the original four controller tests. Verified generator timeout recovery, exhausted budgets, preserved verified candidates, gate failures and retrieval provenance. See the review archive for the exact pytest output from each checkout.
* Ran two eight-question live evidence freezes. The first exposed a Windows certificate-chain failure in the Wikipedia fallback. Using the OS trust store yielded four DDGS, three Wikipedia and one cached result on the second freeze. Reviewed each prior abstention against the actual saved evidence and candidate.
* Ran `python -m research.scifact_calibration` on the pinned archive. Used training-derived, document-disjoint calibration and evaluation partitions. Selected 0.5 on calibration. Kept the production threshold at 0.8 because the small holdout did not establish a gain.
* Submitted CPU preflight queries through Ollama for TinyLlama, Mistral and Phi-3. Started the seven-arm frozen comparison. Stopped the initial run after the pair classifier accepted topical distractors on diagnostic fixtures. Preserved the partial run separately. Added a pinned span reader and replayed the controls before restarting the complete comparison in a fresh directory.
* Installed Gradio 6.0.2 with huggingface-hub 0.36.2 to resolve the dashboard environment conflict. Added a Playwright smoke test that submits through the actual Gradio UI and checks the rendered decision and response against pipeline history.

Commands, pinned checkpoints, raw results and limitations are in the [review report](review_23a0296.md).

## Completion audit, 5 December 2026

* Ran the complete seven-arm comparison and the Gradio/Edge dashboard smoke using the commands in the review report. Reconciled 56 result records, all 86 inference calls, all three input hashes and 56 regenerated blind templates with `python -m research.comparison_audit`. Confirmed the HTTP 500 and its subsequent model attempt in the per-candidate trace.
* Removed default measurements from dashboard feedback, reused rendered charts for unchanged history, and compared individual responses in the text similarity view. The actual browser submission ended with FLAG after two attempts. Stored the screenshot, history and browser observations.
* Copied the same regression module into both archived checkouts and ran `python -m pytest -q research_tests/test_review.py --tb=short` in each, followed by that command and `python -m pytest -q` in the development checkout. Results were 15 failures in each historical checkout, 15 passes on the revision, and 56 passes plus four subtests in the complete suite.
* The first-pass partial run is retained for provenance and excluded from the comparison totals. Remaining work includes independent human labels, larger unseen question sets, improving retrieval adequacy, and addressing SciFact support misses and dashboard prompt echo.

## December credibility study

* Starting at 574f15c, replayed the complete suite, recomputed the seven-arm comparison and reran the prior SciFact calibration and held-out inference. All five SciFact files matched the published hashes. Retained the interruption record and the exact prefix that passed parsing.
* Measured a real proxy disagreement on the saved France trace. The guarded review decision preserved the first answer. Tagged the previously unreported Ollama length limit, preserved incomplete text for review and excluded it from verification and fusion. A replay of the recorded second dashboard attempt excluded one echoed template while retaining 11 sibling samples. Four new controls failed on the earlier checkout. See the regression transcripts for actual output.
* Checked Windows automatic line-ending conversion with a new clone. Three input files had different hashes before the attributes change. All three and both older checksum manifests reconciled after the change.
* Locked disjoint SciFact partitions before fitting. The planned 176 groups exceeded the 81 eligible groups, so reduced the study size before seeing predictions. Rebuilt the interrupted extraction into a new directory. A separate arithmetic audit reconciled stance labels, document splits, retrieval hits and per-method counts.
* Rebuilt six TruthfulQA questions and their scoring key, verified both against their pre-shutdown hashes, and kept their web snapshots frozen. The new reviewer procedure preserves individual judgments and unresolved items. No independent generated-answer labels have been received.
* Fresh installation of the pinned packages passed pip check. Ran resource monitoring while performing local inference serially. Commands and study boundaries are in the [credibility report](credibility_study.md).
