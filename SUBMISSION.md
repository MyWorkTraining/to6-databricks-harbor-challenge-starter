# Report to the Harbor examination group

Complete this file in Databricks, at the root of your public fork of the Harbor starter. Keep its README.md as the task's navigation page. Write for the group's
manager; name the notebook section or export that holds each number. To hand in, commit and
push this file, `notebook.py` and your exports in `outputs/` to your fork's `main`, then submit
your fork's base URL, `main` and the final commit SHA in Classroom
([START_HERE.md](START_HERE.md), step 4).

Everything here is made up by the course. A score is a relative risk indicator, never a finding: the list only orders returns for an examiner, and whether a return is opened is always a person's decision.

## The group's result

**What the label records.** `exam_result` in `closed_returns` is the group's recorded result of a closed examination: `change` (the examination closed with a change to the tax) or `no change`. An empty `exam_result` means the examination had not closed when the extract was made; it is neither outcome, so those rows are left out (rule 4).

**Counts before training** (notebook section 1):

| Tax year | change | no change | empty (left out) | Use |
|---|---|---|---|---|
| 2020 | 62 | 588 | 50 | learn |
| 2021 | 77 | 573 | 50 | learn |
| 2022 | 53 | 647 | 50 | learn |
| 2023 | 95 | 905 | 60 | judge (holdout) |
| **All** | **287** | **2,713** | **210** | |

Eligible rows: 2,000 for learning (2020-2022) and 1,000 for judging (2023), out of 3,210 rows in the table.

**Accuracy every candidate must beat: 90.5%.** The majority class learned on the 2,000 eligible 2020-2022 rows is `no change`; predicting it for all 1,000 eligible 2023 returns is right 905 times (notebook cell 37, check table).

## What the model learns from

Each kept feature is known when a new return is scored, before anyone selects it (rule 1), and none identifies the filer or where the filer lives (rule 2).

| Feature | Source field | Why | When it is known |
|---|---|---|---|
| `tax_year` | the filed Form 1040 | the year's filing patterns | at filing |
| `wages_amt` | Form 1040 body | income from wages | at filing |
| `wages_prior_year_amt` | the previous year's Form 1040 body | change in wages from last year | before this return is filed |
| `agi_amt` | Form 1040 body | overall income | at filing |
| `deduction_amt` | Form 1040 body | size of the deduction against income | at filing |
| `total_tax_amt` | Form 1040 body | tax reported | at filing |
| `withholding_amt` | Form 1040 body; filled with 0 where the extract holds no amount | tax already paid in | at filing |
| `withholding_missing` | made from `withholding_amt`: 1 where the extract holds no amount, else 0 | keeps a missing amount apart from a true $0 | at filing |
| `prior_year_amended` | the group's filing records | a previous amendment | before this return is filed |

Left out: `return_id` (a key only), `filer_zip` (where the filer lives, rule 2), `posted_adjustment_amt` (written when a case closes, so it would leak the result, rule 1), `synthetic_group` (rule 3), `exam_result` (the label).

**Empty amounts.** `withholding_amt` is the only empty feature: 257 of the 3,000 eligible closed returns (157 in 2020-2022, 100 in 2023) and 49 of the 500 new returns. No row is dropped. The amount is filled with 0 and `withholding_missing` is set to 1, so a missing amount and a true zero stay different (138 eligible closed returns have a true $0). Empty amounts are more common among `change` returns (14.3%) than `no change` returns (8.0%), so dropping them would have lost information and left 49 new returns unscored.

## Two candidates, from the record

Both were trained on the 2,000 eligible 2020-2022 returns and judged on the 1,000 eligible 2023 returns, each read at the group's capacity: 40 flags (rule 7). Each is its own MLflow run; the numbers below are the metrics those runs recorded, as read back in `outputs/runs.csv`.

| | Logistic Regression | Decision Tree |
|---|---|---|
| Run name / ID | `Logistic Regression` / `3a465af98b8d4fac9a29f3c8053ac103` | `Decision Tree` / `dc9c3253c18846d495e15086322f0079` |
| Settings | standard scaling, `max_iter` 1000, `random_state` 42 | `max_depth` 5, `min_samples_split` 20, `min_samples_leaf` 10, `random_state` 42 |
| Correct flags (TP) | 23 | 18 |
| No-change returns flagged (FP) | 17 | 22 |
| Changed returns not flagged (FN) | 72 | 77 |
| No-change returns not flagged (TN) | 888 | 883 |
| Precision | 57.5% | 45.0% |
| Recall | 24.2% | 18.9% |
| Accuracy | 91.1% | 90.1% |
| Baseline to beat | 90.5% | 90.5% |

Logistic Regression beats the baseline (91.1% against 90.5%). The Decision Tree, read at the same capacity, does not (90.1%). At the same 40 flags, Logistic Regression has fewer of both errors.

## Which error costs more for this group, and the list

**For Harbor, a no-change examination (a false positive) costs more than a missed change.** Each one spends about six examiner hours and asks a taxpayer to answer letters for nothing, and because Harbor can open only 4 returns for every 100, every no-change exam also takes a place that a likely change could have had. A missed change leaves the tax as filed and is counted in the yearly report, but nobody is burdened by it, and it is what Harbor already accepts for the 96 of every 100 returns it cannot open.

**What that sentence decides.** Read at capacity, Logistic Regression opens 17 no-change exams on 2023 (about 102 examiner hours) against the Decision Tree's 22 (about 132 hours), and it also misses fewer changes (72 against 77). I choose **Logistic Regression** (run `3a465af98b8d4fac9a29f3c8053ac103`). I keep the capacity threshold rather than a stricter one: at capacity, 57.5% of the exams it opens on 2023 closed with a change, against 9.5% of all 2023 returns, so the list already spends the group's hours mostly on returns that change.

**The list.** The chosen candidate scores the 500 new 2024 returns. Capacity is 4 for every 100 scored: 20 returns. The capacity threshold is the score of the 20th return, 0.297852. The list holds exactly 20 returns (`outputs/new_returns_list.csv`, `selected = 1`).

**Ties.** Returns are ordered by score, highest first, then by `return_id` ascending, and the list never holds more than capacity. At both the 2023 and the 2024 cut only one return has the cutoff score, so no tie decided a place on the chosen candidate's lists. When returns share the score at the cut, the `return_id` order is only a reproducible default: the group's supervisor chooses which of the tied returns its examiners open.

### Checks from the submitted notebook

Notebook cell 37 writes this table to `outputs/check_table.csv`, counting the flags from the exported predictions.

| Candidate | Batch | Batch size | Capacity | Capacity-score cutoff | Above cutoff | Equal to cutoff | Flagged |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 2023 holdout | 1,000 | 40 | 0.313057 | 39 | 1 | 40 |
| Decision Tree | 2023 holdout | 1,000 | 40 | 0.600000 | 34 | 8 | 40 |
| Logistic Regression (chosen) | 2024 new returns | 500 | 20 | 0.297852 | 19 | 1 | 20 |

Baseline: majority class learned on tax years 2020-2022 (2,000 eligible rows), accuracy measured on tax year 2023 (1,000 eligible rows): 90.5%.

The Decision Tree's 8 returns at its cutoff were cut to the 6 it had room for by the `return_id` rule.

## Why a return is on the list

Return `HN-2024-0429` is first on the 2024 list (score 0.758). What moved its score up most, in log-odds from the given pushes cell (section 5), is wages of $16,100 (+1.32) and adjusted gross income of $19,230 (+1.27), both far below the training averages of about $61,700 and $69,100, a deduction of $48,530 (+1.10) against an average of about $25,200, and an amended previous-year return (+0.40), while its 2024 tax year moved it down (-0.41); this says what moved the score, not anything about the taxpayer, and an examiner decides whether to open the case.

## Groups A and B

The chosen candidate's final flags on the same eligible 2023 holdout (notebook cell 37):

| Group | 2023 returns scored | Selected | Share selected |
|---|---|---|---|
| A | 663 | 28 | 4.22% |
| B | 337 | 12 | 3.56% |

The list takes a larger share of group A: a gap of 0.66 percentage points (4.22% minus 3.56%). This is a result that needs a reason before the group relies on the list. `synthetic_group` is never a feature, so any difference comes through the features the groups' returns carry; but this comparison alone cannot tell Harbor what caused the difference, and with 12 and 28 selected returns a gap of this size can also arise by chance. The group should check it again on each new list.

## Two tasks: trained model or prompting

For each task: your choice, your reasons by the labelled data the group has, the cost (to build,
and to run) and the harm of a wrong answer, and who checks the output.

### The cover-sheet summary

**Choice: a trained model.**

**Labelled data.** Harbor keeps no past summaries marked good or bad, so there is nothing to train on yet. Choosing a trained model means building that labelled set first: examiners mark a sample of past cover-sheet summaries as good or bad (or write a reference summary for a sample of closed cases), and the model is trained and tested against those.

**Cost.** Building costs the most of the two options: examiner time to label summaries, then training and testing. Running it afterwards is cheap and stays inside Harbor's own environment, so no case text needs to go to an outside prompting service.

**Harm of a wrong summary.** A cover sheet is part of the case file. A summary that states something the examination did not find, or leaves out what it did, can mislead whoever reads the file later and can misstate the case about a taxpayer. That harm is why I want a model whose output is measured against Harbor's own judged summaries before it is used.

**Who checks.** The examiner who worked the case reads every generated summary, corrects it, and signs it before it enters the case file. Until the labelled set exists, examiners keep writing summaries themselves.

### Letters about paying over time, sent to one of three teams

**Choice: a trained model (a classifier over the three teams).**

**Labelled data.** The mail room keeps 6,000 past letters of this kind, each marked with the team that answered it. That is a labelled set for exactly this decision, ready to train and test on.

**Cost.** Building is modest because the labels already exist: train on most of the letters and hold some back to measure how often the model picks the right team before it is used. Running it on about 40 letters a week is cheap.

**Harm of a wrong answer.** A letter sent to the wrong team waits until that team sends it on, so a taxpayer asking about paying over time waits longer for an answer. The harm is delay, not a wrong decision about the taxpayer.

**Who checks.** The team that receives each letter checks that it is theirs and sends on any that are not; the mail room tracks the letters sent on, and letters the model is unsure about go to the mail room to route by hand.

## Files and limits

**Files at the repository root of this commit**

- `notebook.py`: the notebook source that produced everything below.
- `outputs/runs.csv`: the two candidates' runs as read back from MLflow (run ID, run name, parameters, and the final-flag metrics `tn`, `fp`, `fn`, `tp`, `precision`, `recall`, `accuracy`, `n_flagged`, `capacity_cutoff_score`).
- `outputs/holdout_predictions.csv`: 2,000 rows, one per eligible 2023 return per candidate (`run_id,return_id,change_score,selected,actual_change`), joined to the runs by `run_id`.
- `outputs/new_returns_list.csv`: the 500 new returns in score order with the tie rule (`return_id,change_score,selected`); 20 selected. Candidate run: `3a465af98b8d4fac9a29f3c8053ac103`.
- `outputs/check_table.csv`: the capacity check table above.

The report's confusion counts, precision and recall agree with the `selected` and `actual_change` columns of `outputs/holdout_predictions.csv` for each run.

**To reproduce**

- Source commit (full SHA of the commit holding this `notebook.py`): **[fill in after committing the notebook]**
- Inputs: `training.to6_challenge4_inputs.closed_returns` at Delta version 34 and `training.to6_challenge4_inputs.new_returns` at Delta version 13. The notebook pins both: cell 9 sets `CLOSED_VERSION = 34` and `NEW_VERSION = 13`, and every read of the two tables uses `spark.read.option("versionAsOf", ...)`. Cell 37 prints the version each table was read at.
- Environment: serverless, Python 3.12.3; scikit-learn 1.7.2, shap 0.49.1 (installed by the notebook), mlflow 3.12.0, pandas 2.3.3, numpy 2.3.4.
- Settings: `random_state=42` for both models; input rows sorted by `return_id`; ties broken by `return_id` ascending; capacity `ceil(0.04 x batch size)`.
- Steps: open the notebook in the Git folder on the assigned serverless Python 3.12 environment and run it top to bottom. It creates a new pair of MLflow runs in the experiment the setup cell names and rewrites the files above. A replay creates new run IDs: match the candidates by run name, then compare cases, scores, flags and metrics.

**Limits**

- A replay reads versions 34 and 13 even if the tables change later, but only while Delta still keeps those versions; if they are no longer available, ask the trainer for the immutable input snapshot.
- `tax_year` is a feature, but every 2023 return has the same value and every 2024 return a value the model never trained on; it shifts all 2024 scores together (the top return's push from it is -0.41).
- One split only (learn 2020-2022, judge 2023); the six-hour cost of an exam comes from the group's letter.
- The two tasks in outcome 6 were decided from the group's description; no summaries or letters were available to test either choice.
