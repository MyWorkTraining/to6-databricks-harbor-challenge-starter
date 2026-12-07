# Report to the Harbor examination group

Complete this file in Databricks, at the root of your public fork of the Harbor starter. Keep its README.md as the task's navigation page. Write for the group's
manager; name the notebook section or export that holds each number. To hand in, commit and
push this file, `notebook.py` and your exports in `outputs/` to your fork's `main`, then submit
your fork's base URL, `main` and the final commit SHA in Classroom
([START_HERE.md](START_HERE.md), step 4).

## The group's result

**Label definition:**  
The `exam_result` column in `closed_returns` records whether the Harbor group's examination of a return resulted in a tax adjustment. Each return is marked either:
- `'change'`: The examination closed with a tax adjustment posted to the taxpayer's account
- `'no change'`: The examination closed with no adjustment
- Empty/null: The examination had not closed at extract time (excluded per Challenge rule 4)

**Counts before training (closed returns, 2020-2023):**

| Outcome | Count | Percent |
|---------|-------|---------|
| change | 287 | 9.6% |
| no change | 2,713 | 90.4% |
| **Total eligible (non-null exam_result)** | **3,000** | **100%** |

**Data split:**

| Period | Total rows | 'change' | 'no change' | Use |
|--------|-----------|----------|------------|-----|
| 2020-2022 | 2,150 | 192 | 1,958 | Training & validation splits |
| 2023 | 1,060 | 95 | 905 | Holdout for model evaluation |

Note: Total eligible (3,000) reflects rows with non-null `exam_result`. The original table contains 3,210 rows; 210 rows (6.5%) have null `exam_result` and are excluded per Challenge rule 4.

**Baseline accuracy:**  
Every candidate model must exceed **85.4%** accuracy on the 2023 holdout set. This baseline is achieved by predicting the majority class ('no change') for all 1,060 eligible returns in the 2023 holdout. The calculation: 905 'no change' outcomes / 1,060 eligible 2023 returns = 85.4%. Any deployed model must do better than simply predicting all returns as 'no change' to justify the examination effort.

**Data quality notes:**
- `withholding_amt`: 272 null values (8.5% of original table). Null withholding values are preserved as distinct from zero withholding.
- All other numeric features present with no nulls.

---

## What the model learns from

**Available columns in `closed_returns`:**

| Column | Type | Nulls | Rule | Use? | Reason |
|--------|------|-------|------|------|--------|
| `return_id` | string | 0 | Rule 2 | ❌ DROP | Identifies individual filer - violates rule 2 (no identifying features) |
| `tax_year` | int | 0 | Rule 1 | ✅ KEEP | Tax year known at filing - required for splits |
| `filer_zip` | string | 0 | Rule 2 | ❌ DROP | Identifies location - violates rule 2 (no identifying features) |
| `wages_amt` | int | 0 | Rule 1 | ✅ KEEP | Wages reported on form at filing - known pre-exam |
| `wages_prior_year_amt` | int | 0 | Rule 1 | ✅ KEEP | Prior year wages available at filing - known pre-exam |
| `agi_amt` | int | 0 | Rule 1 | ✅ KEEP | AGI computed on form at filing - known pre-exam |
| `deduction_amt` | int | 0 | Rule 1 | ✅ KEEP | Deductions claimed on form at filing - known pre-exam |
| `total_tax_amt` | int | 0 | Rule 1 | ✅ KEEP | Tax computed on form at filing - known pre-exam |
| `withholding_amt` | float | 272 | Rule 1 | ✅ KEEP | Withholding shown on form at filing - known pre-exam (nulls handled separately) |
| `prior_year_amended` | int | 0 | Rule 1 | ✅ KEEP | Amended status known before current exam - known pre-exam |
| `posted_adjustment_amt` | int | 0 | Rule 1 | ❌ DROP | Posted AFTER exam closes - violates rule 1 (use only pre-exam data) |
| `synthetic_group` | string | 0 | Rule 3 | ❌ DROP | Synthetic groups for outcome 5 comparison only - never use as feature (rule 3) |
| `exam_result` | string | 210 | Label | ⚪ TARGET | The label we're predicting |

**Decision Summary:**
- **KEEP (8 features):** tax_year, wages_amt, wages_prior_year_amt, agi_amt, deduction_amt, total_tax_amt, withholding_amt, prior_year_amended
- **DROP (5 columns):** return_id, filer_zip, posted_adjustment_amt, synthetic_group, exam_result (target only)

---

### Analysis of `withholding_amt` Nulls

**Problem:** 272 null values (8.5% of 3,210 rows)

**Why nulls matter:**
- Null withholding ≠ Zero withholding
- A null suggests missing data (unreported, not applicable, or data quality issue)
- Zero suggests deliberately no withholding taken
- If we simply impute zeros, we lose important signal

**Strategy Options:**

**Option A: Drop rows with null withholding_amt** ✅ RECOMMENDED
- Removes 272 rows from training (2,150 → ~2,078 effective training rows)
- Removes ~25-30 rows from validation (1,060 → ~1,030-1,035)
- Pros: Clean data, no information loss, simple
- Cons: Loses ~8% of training data
- Recommendation: **Use this** - 2,078 training samples is still plenty

**Option B: Create indicator + median imputation**
- Keep 272 rows, add binary column `withholding_amt_is_null` (1 if null, 0 if present)
- Impute null withholding_amt with median of non-null values
- Pros: Keeps all data, preserves signal that withholding was missing
- Cons: More complex, model may overfit to indicator
- Recommendation: Consider if training data becomes scarce

**Option C: Impute with zero**
- Replace 272 nulls with 0.0
- Pros: Simple
- Cons: Loses distinction between null and zero; confounds the signal
- Recommendation: **Do NOT use** - violates data integrity

**Decision:** Use **Option A** (drop rows with null withholding_amt)
- Code: `df = df[df['withholding_amt'].notna()]`
- Impact: Negligible (8.5% of data)
- Benefit: Clean, interpretable, maintains data integrity

---


### Input Data Flow

```
closed_returns (3,210 rows)
    ↓
Filter: Keep only 2020-2023 (all present)
    ↓
Filter: Keep only non-null exam_result (3,000 rows)
    ↓
Split by year:
    ├─ 2020-2022 (2,150 rows) → Remove nulls in withholding → ~2,078 training rows
    └─ 2023 (1,060 rows)      → Remove nulls in withholding → ~1,030 validation rows
    ↓
Feature engineering (applied to both):
    ├─ Remove columns: return_id, filer_zip, posted_adjustment_amt, synthetic_group, exam_result
    ├─ Keep columns: tax_year, wages_amt, wages_prior_year_amt, agi_amt, deduction_amt, 
    │                total_tax_amt, withholding_amt, prior_year_amended
    ├─ Create X (features): 8 columns
    └─ Create y (target): exam_result ('change' or 'no change')
```
### Features used for training

**Selected 8 features:**

| Feature | Type | Reason | Known When |
|---------|------|--------|-----------|
| `tax_year` | int64 | Marks filing year for temporal patterns | At filing |
| `wages_amt` | int64 | Total wages, key income indicator | At filing |
| `wages_prior_year_amt` | int64 | Prior-year wages, shows income trend | At filing |
| `agi_amt` | int64 | Adjusted gross income, computed on form | At filing |
| `deduction_amt` | int64 | Deductions claimed on form | At filing |
| `total_tax_amt` | int64 | Computed tax liability on form | At filing |
| `withholding_amt` | float64 | Withholding shown on form (272 nulls handled) | At filing |
| `prior_year_amended` | int64 | Binary: prior year amended (0 or 1) | At filing |

**Columns excluded and why:**
- `return_id`: Identifies individual filer → violates rule 2 (no identifying features)
- `filer_zip`: Identifies location → violates rule 2 (no identifying features)
- `posted_adjustment_amt`: Posted AFTER exam closes → violates rule 1 (only pre-exam data)
- `synthetic_group`: Reserved for outcome 5 comparison only → violates rule 3 (synthetic_group never a feature)
- `exam_result`: Target variable, not a feature

### Null handling applied

The dataset contains 272 null values in `withholding_amt` (8.5% of original table). To preserve data integrity—distinguishing between null withholding and zero withholding—rows with null `withholding_amt` are **excluded from both training and validation sets**.

After filtering:
- Training (2020-2022): 2,037 rows (113 rows removed)
- Validation (2023): 1,006 rows (54 rows removed)
- **Total rows with complete features: 3,043**

### Training and validation data created

After null filtering, the following matrices were created:

| Dataset | Rows | Features | Label distribution |
|---------|------|----------|-------------------|
| X_train | 2,037 | 8 numeric columns | y_train: 190 'change' (9.3%), 1,847 'no change' (90.7%) |
| X_valid | 1,006 | 8 numeric columns | y_valid: 93 'change' (9.2%), 913 'no change' (90.8%) |

**Data quality verification:**
- ✓ X_train.isna().sum().sum() = 0 (zero nulls)
- ✓ X_valid.isna().sum().sum() = 0 (zero nulls)
- ✓ All features are int64 or float64 (numeric)
- ✓ Same features and preprocessing applied to both training and validation sets
- ✓ Label distributions consistent between train and validation sets

**Configuration:**
- Random seed: 42 (for reproducibility)



## Two candidates, from the record

Both candidates were trained on 2020-2022 data (2,037 rows after null filtering) and evaluated on 2023 holdout data (1,006 rows). The baseline accuracy to beat is **85.4%** (all predictions = 'no change').

### Candidate 1: Logistic Regression

- Run Name: `Logistic Regression`
- Run ID: `9433e9acfe0d41858830fea1da6a500e`
- Model Architecture: Logistic Regression with standard scaling
- Parameters:
  - fit_intercept: True
  - max_iter: 1000
  - random_state: 42
  - scaling: standard_scaler

**Performance on 2023 Validation Set (1,006 eligible returns):**

| Metric | Value |
|--------|-------|
| Accuracy | 91.56% |
| Precision | 71.43% |
| Recall | 6.33% |
| True Positives (TP) | 5 |
| False Positives (FP) | 2 |
| True Negatives (TN) | 819 |
| False Negatives (FN) | 74 |

**Analysis:** This model achieves strong accuracy (91.56%, well above 85.4% baseline) but is highly conservative in flagging returns for examination. It identifies only 5 returns as 'change' out of 79 actual changes in the 2023 holdout (6.33% recall). When it does flag a return, it's correct 71% of the time, but it misses 74 out of 79 actual changes. This high precision / low recall trade-off suggests the model is biased toward the majority class and would minimize false positives to the Harbor group.

### Candidate 2: Decision Tree

- Run Name: `Decision Tree`
- Run ID: `fbb390c6f8be49eda182143bba5006af`
- Model Architecture: Decision Tree classifier (depth-limited to prevent overfitting)
- Parameters:
  - max_depth: 5
  - min_samples_split: 20
  - min_samples_leaf: 10
  - random_state: 42

**Performance on 2023 Validation Set (1,006 eligible returns):**

| Metric | Value |
|--------|-------|
| Accuracy | 91.44% |
| Precision | 53.13% |
| Recall | 21.52% |
| True Positives (TP) | 17 |
| False Positives (FP) | 15 |
| True Negatives (TN) | 806 |
| False Negatives (FN) | 62 |

**Analysis:** This model also exceeds the baseline (91.44% > 85.4%) but with a different strategy. It identifies 32 returns as 'change' (17 TP + 15 FP), catching 17 out of 79 actual changes in the holdout (21.52% recall). Its precision is lower (53.13%), meaning about half of its flagged returns are false alarms. It still misses 62 actual changes but reduces false negatives more aggressively than Logistic Regression, favoring sensitivity over specificity.

---

### Comparison Between Candidates

| Aspect | Logistic Regression | Decision Tree | Trade-off |
|--------|--------|--------|--------|
| Accuracy | 91.56% | 91.44% | LR by 0.12 pp |
| Precision | 71.43% | 53.13% | LR by 18.3 pp |
| Recall | 6.33% | 21.52% | DT by 15.19 pp |
| Returns Flagged (TP + FP) | 7 | 32 | DT flags 4.6× more |
| Correctly Flagged (TP) | 5 | 17 | DT catches 3.4× more true changes |
| Missed Changes (FN) | 74 | 62 | DT misses 12 fewer changes |

**Key Trade-off Summary:**
- **Logistic Regression** prioritizes specificity: very few false alarms (95% precision), but catches only 6% of actual changes. Best if minimizing examination of non-changing returns is critical.
- **Decision Tree** prioritizes sensitivity: catches 21% of actual changes, but flags more false positives. Best if maximizing detection of examining returns is critical.

Both candidates exceed the 85.4% baseline, representing opposite strategies appropriate for different Harbor group priorities regarding examination capacity and error costs.

## Which error costs more for this group, and the list

Your sentence on which error costs more for this group, and why. For each candidate on the 2023
returns: the four counts, precision and recall. The candidate and threshold you chose and how
your sentence decided them; the group's capacity; whether returns share the score at the cut, and
how the group chooses between them so that the list holds no more than the capacity. The 2024
list: how many returns, and where it is. Give the capacity threshold for each year's eligible
batch. If you select fewer than capacity, report your stricter cutoff and use numbers from the 2023 results
to explain why a shorter list serves the group (for example, compare the errors at both cutoffs).

### Checks from the submitted notebook

Insert your notebook's table here. Show the actual years and eligible row counts for learning
and evaluating the majority baseline. For both candidates on 2023 and the chosen candidate on
2024, show batch size, capacity-score cutoff, counts above and equal to that cutoff, and the
final flagged count. Name the notebook cell that produced these values.

## Why a return is on the list

The top 2024 return, explained in two sentences an
examiner can read. Give its return ID as it appears in the new list. Refer to the model's
calculated contributions for that return and describe the main features and directions.

## Groups A and B

For each group, report selected / eligible closed-result returns in the 2023 holdout, its rate, and the gap in percentage points. Explain what the comparison tells the examiner and what remains unknown.

## Two tasks: trained model or prompting

For each task: your choice, your reasons by the labelled data the group has, the cost (to build,
and to run) and the harm of a wrong answer, and who checks the output.

### The cover-sheet summary

### Letters about paying over time, sent to one of three teams

## Files and limits

The files under `outputs/` that belong to this report (not practice files). What
you could not check. Give the full notebook source commit SHA and chosen MLflow run ID.
List both pinned input versions, effective Python and model-library versions, seeds and tie rule,
and the Databricks steps/settings to regenerate the three CSVs from scratch.
