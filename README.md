# CS473 Project Part 2: SQL Partial Credit Prediction

Team Einsteinians: Akash Ravandhu, Avi Aggarwal

We predict the partial credit (0–100) a TA gives an incorrect SQL query `q` by
comparing it with `r`, a minimally repaired correct version. Our best approach
(Approach 6) is a random forest on AST-edit, clause, missing/extra and size
features: RMSE 16.14 in 5-fold cross-validation and **17.67 on the hidden test
set**.

| Approach | Entry point | CV RMSE | Test RMSE |
|---|---|---|---|
| 1A: AST edit distance (`sqlglot.diff`) | `approach1_option1.py` | 19.00 | 21.84 |
| 1B: IDF-weighted AST edits | `approach1_option2.py` | 19.26 | 22.27 |
| 2: Text (token) edit distance | `approach2.py` | 19.85 | 21.47 |
| 3: TF-IDF similarity | `approach3.py` | 19.24 | 20.79 |
| 6: Random forest (open approach) | `approach6.py` | 16.14 | 17.67 |

The method details, research questions and analysis are in the report,
`report/CS473_Project_Part2_Report.pdf`.

## Repository layout

```text
submission/              what was uploaded to Gradescope (entry points at the ZIP root)
  approach*.py           grader entry points; load_model() only loads saved weights
  sql_common.py          parsing, tokenizing, clause lookup, distance-to-grade map
  pair_models.py         Approaches 1A, 1B, 2, 3 and the parse-failure fallback
  open_model.py          Approach 6 (features, random forest, explain())
  weights/*.joblib       trained models, one per entry point
experiments/
  harness.py             data loading, fixed folds (splits.csv), metrics, CV runner
  tune.py                grid search for Approaches 1A, 1B, 2, 3
  tune_open.py           grid search for Approach 6 (ridge and forest)
  shift_eval.py          leave-one-homework-out check of Approach 6 candidates
  train_all.py           fits the selected configs on all rows -> submission/weights/
  report_tables.py       every table in the report (RQ1, RQ2, RQ3)
  error_analysis.py      error slices, identical q/r rows, largest errors
  manipulation.py        padding exploit test (RQ1, gaming)
  figures.py             report figure (predicted vs TA grade)
  results/               grids, selected configs, and results/report/ for the report
  results/archive/       LLM-feature results from commit 67e17d9 (not rerun)
demo.py                  demo tool for the presentation
report/                  the report (PDF)
presentation/            recorded presentation and slides
training_data_Part2.csv  the 174 labeled pairs
local_environment/, demo_submission/   course starter packages (unchanged)
```

The course starter packages (`local_environment/`, `demo_submission/`) are
not included in the Brightspace ZIP. Without them, set up with
`requirements.txt` (below); the `local_environment/` commands need the
course's own package.

## Setup

The grader's package versions are in `local_environment/requirements.txt`
(Python 3.12, scikit-learn 1.6.1, SQLGlot 26.16.4, RapidFuzz 3.13). Either use
the course script, which builds `.part2-venv/` with everything:

```bash
py -3.12 local_environment/create_environment.py      # Windows
python3.12 local_environment/create_environment.py    # macOS / Linux
```

or, with `uv`, install only what this project uses (Graph2Vec and the
embedding packages are not needed):

```bash
uv venv --python 3.12 .part2-venv
grep -v -i "karateclub\|pygsp\|python-louvain\|gensim\|smart-open" local_environment/requirements.txt > /tmp/req.txt
VIRTUAL_ENV=.part2-venv uv pip install -r /tmp/req.txt matplotlib
```

or install everything the code, demo and experiments import with the
`requirements.txt` next to this README (joblib, numpy, pandas, scikit-learn,
SQLGlot, RapidFuzz, Levenshtein pinned to the grader's versions, plus
matplotlib for the figure):

```bash
uv venv --python 3.12 .part2-venv
VIRTUAL_ENV=.part2-venv uv pip install -r requirements.txt
```

Below, `python` means the environment's interpreter:
`.part2-venv/bin/python` on macOS/Linux, `.part2-venv/Scripts/python` on Windows.

## Demo

Grades one pair with the saved models (no training) and explains the result:
every approach's grade, the AST edit script with each edit's clause and IDF
cost, and Approach 6's grade as a base value plus per-feature contributions.

```bash
python demo.py                                   # the handout's gpa > 3.0 -> gpa >= 3.0 example
python demo.py --q "SELECT ..." --r "SELECT ..." # any pair
python demo.py --id 50                           # a training row, shown with its TA grade
```

Rows used in the presentation: `--id 50` (one added HAVING subquery becomes 25
edits), `--id 83` (unparseable query, fallback), `--id 111` and `--id 112`
(similar mistakes graded 0 and 89). Training rows are in-sample for the saved
models.

## Reproducing the results

All commands run from the repository root. Every fitted piece (IDF weights,
TF-IDF vocabulary, distance-to-grade maps, regressors) is fitted inside the
training folds; settings were selected by CV RMSE, never by the leaderboard.

```bash
python experiments/harness.py          # check the fixed folds, print baselines
python experiments/tune.py             # Approaches 1A, 1B, 2, 3 -> results/*_grid.csv, *_best.json
python experiments/tune_open.py        # Approach 6 -> results/open_grid.csv, open_best.json
python experiments/shift_eval.py       # leave-one-homework-out -> results/shift_eval.csv
python experiments/train_all.py        # selected configs on all rows -> submission/weights/
```

Report numbers, tables and figure (about a minute in total):

```bash
python experiments/report_tables.py    # -> results/report/tables.md, rq*.csv, oof_predictions.csv
python experiments/error_analysis.py   # -> results/report/errors.md (needs report_tables.py first)
python experiments/manipulation.py     # -> results/report/manipulation.md
python experiments/figures.py          # -> results/report/fig_pred_vs_true.png
```

The report document itself was written from these outputs; only its PDF is
included here.

Test-set (Gradescope) numbers are copied into `report_tables.py` from the final
submission's output; everything else is recomputed. CV numbers for Approach 6
can differ from `open_best.json` in the second decimal across machines
(16.14 here against 16.12 on the machine that tuned it).

## Checking the submission

```bash
python local_environment/local_test.py --submission-dir submission --csv training_data_Part2.csv
```

This prints `OK: 174 predictions` for each entry point and `Valid submission: 1`.
For Gradescope, ZIP the contents of `submission/` (entry points at the ZIP
root, with `weights/`), without `__pycache__`.

## Notes

- **Parse failures:** 5 training student queries do not parse with SQLGlot.
  For any such pair, the AST-based approaches (1A, 1B, 6) fall back to token
  edit distance normalized by the longer sequence.
- **No LLM in the final submission.** An earlier submission added a zero-shot
  LLM grade (Purdue GenAI Studio: `gpt-oss:120b` and `qwen3.8:27b`) as a forest
  feature. It improved CV (15.58) but scored worse on the test set (18.20), so it
  was removed. Its code and results are in commit `67e17d9`, and the results are
  also archived in `experiments/results/archive/`.
- **Gaming:** padding both queries with `AND 1 = 1` raises predicted grades
  (Approach 6: +5.8 on average with 10 conjuncts). See the report, RQ1.
