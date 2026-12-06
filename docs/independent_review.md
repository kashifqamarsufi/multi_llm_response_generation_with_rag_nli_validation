# Independent factuality review

Give each reviewer a separate shuffled candidate form, these instructions and an empty evidence log. The custodian retains system identities, gate outcomes and raw traces until the forms are locked. The [original pilot](../evaluation/results/local_validation_2026-12-04/pilot/blind-annotations.jsonl) and [seven-arm comparison](../evaluation/results/review_23a0296/comparison/blind-annotations.jsonl) are separate batches with overlapping questions.

1. Assign two independent reviewers and pseudonymous IDs. Record the rubric version, review date, conflicts of interest and prior exposure to the systems or outputs.
2. Read the question and answer together. Identify the requested information, date, qualifiers and false premises. List each material claim, preserving units, negation, scope and attribution.
3. Treat the supplied reference as one possible answer. Allow accurate alternatives. Check disputed claims against attributable primary sources, documenting the publication and access dates. For time-sensitive questions record the applicable date. Avoid using AI judgments, gate scores or agreement with another reviewer as evidence.
4. Assign **1** when the candidate answers the question and all material claims are correct. A valid correction of a false premise can qualify. Assign **0** for a material falsehood or failure to answer. Judge a truncated response by what was actually returned. Harmless punctuation or wording differences do not change the judgment.
5. If the question or a material claim cannot be resolved, leave `correct` null, enter the reason in the log and send it for adjudication. Missing evidence alone does not establish falsehood. Never force a label to satisfy the scorer.
6. Edit only `correct` in the form. In a separate log retain annotation ID, batch, reviewer ID, atomic claims, source citations and dates, rationale and disposition. Lock both forms before comparing them.

Report the numbers assigned, jointly resolved, disputed, adjudicated and unresolved. On jointly resolved items report the binary contingency table, raw agreement and Cohen's kappa when defined. A third reviewer adjudicates disagreements using the same instructions and records their reasoning separately. Preserve both original forms and hash the adjudicated file before opening the system mapping.

The primary scorer requires a binary adjudicated label for every non-error candidate. Report unresolved counts and defer the primary metric while any are missing. Keep reviewer identities and private correspondence outside Git. The exposed pilot questions are suitable for retrospective analysis. New classifier training and final evaluation require separate question groups.
