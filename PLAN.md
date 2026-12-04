# Part 2 Plan: SQL Partial Credit Prediction

Sources: `Part2.pdf` (handout), `submission-instructions.md` (Gradescope rules), `training_data_Part2.csv` (174 rows, 56 questions, 2 DBs).

**Deadlines**
- Code (leaderboard): **Mon 12/7**
- Report, slides, recorded presentation: **Wed 12/9**
- Self/peer reviews: per Ed/email instructions

## Schedule at a glance

| When | Steps |
|---|---|
| Fri 12/4 | 0, 1, 2, 3 |
| Sat 12/5 | 4, 5, 6, 7, 8 |
| Sun 12/6 | 9, 11 (first full submission), start 10 |
| Mon 12/7 | 11 (final submission), 10, 12 |
| Tue 12/8 | 13, start 14 |
| Wed 12/9 | 14 (record + submit), 15 |

## What gets submitted

`Valid submission=1` needs AST Options A and B, Approach 6, and at least two of Approaches 2-5 all running successfully. Exact filenames, at the ZIP root:

| File | Method | Status |
|---|---|---|
| `approach1_option1.py` | Option A: library AST edit distance | Required |
| `approach1_option2.py` | Option B: IDF-weighted AST edits | Required |
| `approach1_option3.py` | Option C: rubric/custom-weighted AST edits | Optional, runs last |
| `approach2.py` | Text edit distance | Planned baseline |
| `approach3.py` | SQL TF-IDF similarity | Planned baseline |
| `approach6.py` | Open approach | Required |

Unused placeholders (`approach4.py`, `approach5.py`, and `demo_model.py` once nothing imports it) are removed from the final ZIP.

---

## 0. Logistics and decisions (do first)

- [x] Download the **`demo_submission`** and **`local_environment`** starter packages and extract them side by side here.
- [ ] Get the anonymous leaderboard name (probably same as Part 1).
- [ ] Confirm the two baselines. Recommendation: **2 (Levenshtein)** and **3 (TF-IDF)**. Cheap, explainable, and good features for Approach 6.
  - Fallback if one underperforms: **4 with `jina_code`**, a code embedding model that staff supply with an evaluation cache, so it costs little at grading time.
  - Avoid 5 (Graph2Vec): it learns little from ~350 tiny graphs.
- [ ] Decide **RQ3 vs Related Work**. Recommendation: RQ3 on Approach 6 (feature sets or blend weights), since it falls out of the tuning anyway.
- [ ] Split work between team members. The presentation requires everyone to contribute.

## 1. Project setup

- [ ] `git init`, `.gitignore`: `.part2-venv/`, `local_assets/`, `__pycache__/`, `credentials.py`, `.part2-validation/`, `submission.zip`.
- [ ] Build the grader environment from this folder (the parent of `local_environment/` and `demo_submission/`): `py -3.12 local_environment/create_environment.py`. It creates `.part2-venv/` here and needs several GB for CPU PyTorch. Success prints `"status": "passed"` and `Environment ready:`.
  - Add `--download-encoders` only if Approach 4 is used; it writes `local_assets/`.
  - Pinned versions that matter: SQLGlot **26.16.4**, RapidFuzz 3.13.0, scikit-learn 1.6.1, NumPy 1.26.4, SciPy 1.12.0, APTED 1.0.3, zss 1.2.0.
  - Develop and pickle weights in this environment only: `sqlglot.diff` output and joblib pickles depend on library versions.
  - NLTK is **not** installed on the grader: no NLTK stop words or stemmers.
- [ ] Run the placeholder demo once: `.part2-venv/Scripts/python local_environment/local_test.py --submission-dir demo_submission --csv demo_submission/demo_training_sample.csv`. Expect 8 `OK: 8 predictions` and `Valid submission: 1`.
- [ ] Keep `demo_submission/` untouched as the reference; our code lives in `submission/`.
- [ ] Layout, mirroring Part 1:
  ```
  submission/    entrypoints, helpers, weights/   (becomes the ZIP root)
  experiments/   harness, tuning, RQ scripts, results/
  docs/          per-approach notes
  report/        report, figures, slides
  ```
- [ ] `requirements.txt` (grader versions), `README.md` skeleton.

## 2. Data loading and parsing (shared helper in `submission/`)

- [ ] Normalizer: strip whitespace, remove zero-width chars (`​`). The same function runs at training and prediction time.
- [ ] Parse `q` and `r` with `sqlglot.parse_one(..., dialect="sqlite")`. Log parse failures on the training data.
- [ ] **Parse-failure fallback** (required by the grader, and it must be documented). Each AST method falls back to token-level edit distance. If even tokenization fails, predict the training mean.
- [ ] Question id is `"hw_num:question_number"`. Unseen questions are possible at grading time, so **no method may depend on per-question training data**. With ~3 rows per question, per-question models are pointless anyway.
- [ ] Quick EDA for the report:
  - grade distribution and per-DB/HW means;
  - query lengths;
  - the 4 rows where `q == r` but the grade is 80-95. No method can explain them; keep them and note them.
- [ ] Look through `manual_explanation` to see which clause changes cost the most points (feeds Option C and the Approach 6 features). Use it for analysis only; it is not available at prediction time.

## 3. Evaluation harness (`experiments/harness.py`)

- [ ] Fixed **5-fold split** saved to `experiments/splits.csv`, stratified by grade bin and DB, with each question's rows spread across folds (handout: "preserve coverage of questions and score levels"). Use the same folds for every approach.
- [ ] Secondary check: grouped-by-question folds. The evaluation set may contain unseen questions, so a model that only works on seen questions should show up here.
- [ ] Metrics, matching the grader: RMSE (primary) and MAE over all records with equal weight, Pearson, # under-predictions and # over-predictions. Also break them down per DB and per HW.
- [ ] Baselines: global mean (RMSE ≈ 21.5) and global median. Every approach must beat these.
- [ ] `cross_validate(fit_predict)` returning fold mean/std plus pooled out-of-fold predictions. With 174 rows, pooled OOF is less noisy than fold means.
- [ ] **Every fitted piece is fit inside the training folds only**: IDF, vocabulary, distance-to-grade mapping, regressors. Select configurations by CV RMSE, never by leaderboard feedback (instructions §1).

## 4. Distance-to-grade mapping (shared by all similarity approaches)

Each approach produces a distance or similarity; converting it to 0-100 is part of the model.

- [ ] Options: `100 - c * d`, linear regression on `d`, isotonic regression. Fit on training folds; keep the parameter count small (~140 training rows per fold).
- [ ] **Always clip to [0, 100] and return plain Python `float`s.** The grader does not clip: an out-of-range value, NaN or NumPy scalar invalidates the whole method.
- [ ] Optional upward bias shift to cut under-predictions; report its RMSE cost.

## 5. Approach 1A: library AST edit distance → `approach1_option1.py`

- [ ] `sqlglot.diff(ast_q, ast_r)` gives an edit script of `Insert`, `Remove`, `Update`, `Move` and `Keep`.
- [ ] Distance = count of non-`Keep` edits. Variants: per-type weights (tuned), normalized by AST node count of `r` or by `max(|q|, |r|)`.
- [ ] Document how each edit type is counted (the handout requires it), using the `gpa > 3.0` → `gpa >= 3.0` example.
- [ ] Check `diff` by hand on a few rows; it can produce large scripts for small changes.
- [ ] If `sqlglot.diff` misbehaves, APTED / zss (both on the grader) are documented tree-edit alternatives.

## 6. Approach 1B: IDF-weighted AST edits → `approach1_option2.py`

- [ ] Node label = node type, plus identifier/literal where present (e.g. `Column:order_dow`, `Join`, `Count`).
- [ ] IDF per label computed over the **training-fold queries only** (q and r of the training rows). This uses no grades, so there is no label leakage. Unseen labels get the maximum IDF.
- [ ] Edit cost = sum of IDF over the nodes each edit touches. Same normalization and mapping options as 1A.
- [ ] Variant: IDF on node type only vs on type plus identifier.

## 7. Approach 2: text edit distance → `approach2.py`

- [ ] `rapidfuzz.distance.Levenshtein` on (a) characters after whitespace normalization and (b) SQL token sequences from the sqlglot tokenizer.
- [ ] Normalizations: by `len(r)`, by `max(len)`, by `len(q) + len(r)`, and `normalized_similarity`.
- [ ] Case-fold keywords; keep identifiers and literals.

## 8. Approach 3: TF-IDF cosine → `approach3.py`

- [ ] Tokenize with the sqlglot tokenizer into keywords, identifiers, operators and literals. Document the tokenization.
- [ ] Settings: unigrams vs 1-2 / 1-3 token n-grams, sublinear TF, literal masking on/off.
- [ ] Fit the vectorizer on training-fold queries only. Similarity = cosine(q, r), then the mapping from step 4.

## 9. Approach 6: open approach → `approach6.py`

- [ ] Recommended: a small regularized regression (ridge) on the scores of 1A, 1B, 2 and 3, plus:
  - per-clause change counts: SELECT, FROM/JOIN, WHERE, GROUP BY, HAVING, ORDER BY, subquery/CTE, DISTINCT, aggregate function;
  - AST sizes of q and r, and their length ratio;
  - a DB indicator, if it helps.
- [ ] Tune α on the folds. Compare against a plain weighted blend of the approach scores.
- [ ] Keep coefficients readable: they are the explainability story ("a missing JOIN costs ~X points").
- [ ] Optional Option C (`approach1_option3.py`): per-clause edit weights derived from those coefficients or from reading the explanations.
- [ ] LLM: API access exists **only in `approach6`**, with a budget of 150 calls. The handout discourages fully LLM-based grading and requires a robustness and transparency justification. Recommendation: skip it, or use it only as one feature with a no-API fallback.

## 10. Research questions and analysis

- [ ] **RQ1** table: RMSE, MAE, Pearson and under/over counts for every approach plus the baselines, on the same folds. Give the best settings for at least the top 2 approaches.
  - Per-DB and per-HW breakdown (robustness across "both databases and all questions"), plus the grouped-by-question check.
  - For the best approach: explainability, compute cost, robustness.
  - Gaming: can a student pad `q` (e.g. extra correct-looking clauses) to raise the score? Try a couple of synthetic examples.
- [ ] **RQ2**: 1A vs 1B (vs 1C), same table format.
- [ ] **RQ3** (if chosen): at least 2 design choices of the best approach, holding everything else fixed; table or plot of RMSE.
- [ ] Error analysis: largest errors, the `q == r` rows, under-prediction cases.
- [ ] Every number in the report comes from a committed script in `experiments/`. Part 1 had some that didn't.

## 11. Submission (first full run Sun 12/6, final Mon 12/7)

- [ ] Train the final models on all 174 rows and save artifacts to `submission/weights/`. `load_model` locates them via `weights_dir` or `Path(__file__).resolve().parent`, and never trains.
- [ ] Interface checks:
  - every supplied `id` is returned exactly once, as `{"id", "score"}` only;
  - IDs are random strings and row order changes, so nothing is keyed on the original `id`;
  - no reads of `db_instance_path` or the training CSV;
  - no subprocesses, downloads or `nltk`;
  - no files written next to the code, which is read-only.
- [ ] Local test on a held-out CSV:
  `.part2-venv/Scripts/python local_environment/local_test.py --submission-dir submission --csv <validation.csv>` → must print `Valid submission: 1`, exit 0.
  - The checker only validates the interface (it passes `submission/weights` as `weights_dir` and puts `submission/` on `sys.path`). It computes **no** RMSE; accuracy comes from our harness.
- [ ] Also test a CSV with an unparseable query and an unseen question id.
- [ ] Runtime: methods run sequentially within a 38-minute total. Expect seconds per method; check memory stays well under 4.8 GB.
- [ ] Build the ZIP with entrypoints at the root. Exclude venvs, `local_assets/`, caches, `__pycache__`, `.part2-validation/`, test outputs and unused placeholders. Limits: under 100 MB and 256 files.
- [ ] Upload to the Part 2 Gradescope assignment with the anonymous name and all members added. 6 admitted submissions per day (resets at midnight ET); crashes count.
- [ ] Check every method's RMSE (101 means it failed) and that `Valid submission` = 1.

## 12. Demo tool

- [ ] Small CLI, `python demo.py --q "..." --r "..."`, that loads the saved weights and prints the predicted grade with an explanation (edit script, top feature contributions). No training at run time. Needed for the presentation.

## 13. Report (3-5 pages, excluding references)

- [ ] Methods: all approaches, parsing/preprocessing, the parse-failure fallback, normalization/weighting, and parameters.
- [ ] Research questions (RQ1, RQ2, RQ3 or related work) with labeled tables and figures.
- [ ] Explainability assessment per method, including cases where explanations mislead.
- [ ] Conclusion: best method, key limitations, one future direction.
- [ ] If an LLM is used: model ID, prompt and settings.
- [ ] **Check the page count.** Part 1's report ran to 8 pages against a 3-5 page limit.

## 14. Slides and recorded presentation (20-30 min)

- [ ] Problem intro, demo of the tool (step 12), the methods and key choices, main results, explainability, lessons learned, future work.
- [ ] Every team member presents a part.
- [ ] Export the slides, record, and check the length is within 20-30 min.

## 15. Self and peer reviews

- [ ] Each member completes the form per the Ed/email instructions.
