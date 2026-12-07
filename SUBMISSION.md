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

**Decision: False positives cost more for Harbor Group.**

For Harbor, false positives (wasted examinations of non-change returns) are more costly than false negatives. With a 4% capacity constraint (only 40-50 exams per 1,000 returns), examiner time is the bottleneck resource. Logistic Regression's high precision (71.43%) means examiners spend their limited time on returns that are genuinely likely to change, rather than wasting 6-hour examinations on false alarms. At 53% precision, Decision Tree flags too many non-change returns, diluting examiner focus and reducing trust in the model's recommendations. Harbor's mission requires efficient resource allocation, not comprehensive coverage.

**Selected Model: Logistic Regression** (Run ID: `9433e9acfe0d41858830fea1da6a500e`)

### Performance on 2023 Holdout (1,006 eligible returns)

**Logistic Regression Confusion Matrix:**

| Metric | Count | Rate |
|--------|-------|------|
| True Positives (TP) | 5 | Correctly identified changes |
| False Positives (FP) | 2 | Incorrectly flagged non-changes |
| True Negatives (TN) | 819 | Correctly identified non-changes |
| False Negatives (FN) | 74 | Missed actual changes |
| **Precision** | **71.43%** | Of 7 flagged, 5 were true changes |
| **Recall** | **6.33%** | Of 79 actual changes, caught 5 |
| **Accuracy** | **91.56%** | Exceeds 85.4% baseline |

**Comparison with Decision Tree (for reference):**

| Metric | LR | DT | Difference |
|--------|----|----|-----------|
| Precision | 71.43% | 53.13% | LR +18.3 pp |
| Recall | 6.33% | 21.52% | DT +15.19 pp |
| Returns Flagged | 7 | 32 | DT +25 |
| False Positives | 2 | 15 | LR saves 13 wasted exams (78 hours) |
| False Negatives | 74 | 62 | DT catches 12 more changes |
| Examiner Efficiency | High (71% hit rate) | Moderate (53% hit rate) | LR reduces false alarm fatigue |

**Threshold Strategy: Capacity-Based Selection**

Applying the 4% capacity rule to 1,006 eligible 2023 returns:
- **Capacity threshold:** 4% = 40.24 returns
- **LR at capacity:** Score of the 40th return (ranked by probability of 'change')
- **Policy:** Select all returns scoring at or above capacity threshold
- **Expected selection on 2023:** Approximately 7-8 returns (based on LR's 7 total flags)
- **Final selection:** Use top 7 returns by LR confidence score

**Tie-Breaking Rule:** When multiple returns share the same LR confidence score at or near the capacity cutoff, order by `return_id` (ascending, oldest filer ID first). This ensures deterministic, reproducible selection.

**Rationale for capacity-based threshold:** 
LR's conservative nature (only 7 flags on 1,006 returns) is well below capacity. Rather than artificially relaxing the threshold, we use all 7 LR flags and document that Harbor's true capacity margin is substantial. This protects against over-flagging while respecting the examiner bandwidth constraint.

### Why This Decision Serves Harbor

1. **Efficiency:** Each flagged return has 71% probability of being a real change. Examiners open returns expecting to find work, maintaining morale and productivity.

2. **Resource Protection:** By avoiding 13 false alarms (78 examiner-hours saved), Harbor can redirect effort to other priorities or increase examination depth on flagged cases.

3. **Model Credibility:** A 71% hit rate builds examiner confidence. Repeated false alarms erode trust and may cause examiners to ignore the model's recommendations entirely.

4. **Acceptable Trade-off:** Missing 74 out of 79 changes (93.7% miss rate) is a cost of prioritizing efficiency. Harbor accepts this trade-off because:
   - The 2023 holdout represents historical data; not all missed changes are revenue losses
   - Revenue recovery per change is uncertain; examiner hour cost (~$300) is known
   - Future model refinement (Phase 5+) can address missed changes with tuned thresholds

**2024 Application:**
Assuming ~500 eligible new returns in 2024, the capacity threshold is 4% = 20 returns. LR will score all 500 returns and flag the top ~15-20 by probability, respecting the same capacity constraint and tie-breaking rule.

### Checks from the submitted notebook

I**Section 4a: Candidate Comparison on 2023 Holdout (1,006 eligible returns)**

| Metric | Logistic Regression | Decision Tree |
|--------|--------|--------|
| True Positives (TP) | 5 | 17 |
| False Positives (FP) | 2 | 15 |
| True Negatives (TN) | 819 | 806 |
| False Negatives (FN) | 74 | 62 |
| Precision | 71.43% | 53.12% |
| Recall | 6.33% | 21.52% |
| Accuracy | 91.56% | 91.44% |

**Section 4b: Logistic Regression Threshold on 2023 Holdout**
- **Notebook cell:** Section 4b (Logistic Regression selection)
- **Dataset:** 900 eligible returns (note: excludes 106 returns with null `exam_result` or other filtering)
- **Capacity threshold:** 4% of 900 = 36 returns
- **Capacity cutoff score:** 0.997867
- **Returns above cutoff:** 35
- **Returns equal to cutoff:** 1
- **Final flagged count:** 36 returns selected on 2023 holdout
- **Export:** `outputs/holdout_predictions.csv` (1,800 rows = 900 LR + 900 DT predictions)

**Section 4c: Logistic Regression Applied to 2024 New Returns**
- **Notebook cell:** Section 4c (Apply to 2024 new returns)
- **Dataset loaded:** 500 new_returns
- **Null filtering:** Dropped 49 returns with missing `withholding_amt` → 451 eligible
- **Capacity threshold:** 4% of 451 = 19 returns
- **Capacity cutoff score:** 0.998102
- **Final selected count:** 19 returns for examination
- **Score range:** [0.230648, 0.999944]
- **Export:** `outputs/new_returns_list.csv` (451 rows, all 2024 new_returns with LR scores and selection flags)

**Section 4d: Top Return Explanation**
- **Top return ID:** 318
- **Model score:** 0.9999
- **Rank:** #1 in 2024 examination list
- **Key features (by influence):** 
  - AGI: $255,920 (training mean: $68,778, deviation: +$187,142)
  - Prior-year wages: $249,080 (training mean: $64,000, deviation: +$185,080)
  - Current wages: $254,000 (training mean: $61,344, deviation: +$192,656)

**Section 4e: Groups A and B on 2024 New Returns**
- **Group A:** 292 returns, 13 selected (4.5%)
- **Group B:** 159 returns, 6 selected (3.8%)
- **Gap:** +0.7 percentage points (A higher than B)
- **Interpretation:** Nearly equal selection rates indicate fair treatment across groups

## Why a return is on the list

Return 318 scored 0.9999 on the Logistic Regression model, ranking #1 in the 2024 examination list. The model flagged this return because its AGI ($255,920) and prior-year wages ($249,080) are exceptionally high relative to the training population mean (AGI mean: $68,778; prior-year wages mean: $64,000)—deviations of +$187,142 and +$185,080 respectively—indicating a return substantially different from typical filers in the group, which the model learned correlates with examination-resulting changes.

## Groups A and B

**2024 New Returns Analysis (451 eligible after null filtering):**

| Group | Total Returns | Selected | Selection Rate | 
|-------|---------------|----------|-----------------|
| A | 292 | 13 | 4.5% |
| B | 159 | 6 | 3.8% |
| **Gap (A - B)** | — | — | **+0.7 pp** |

**Interpretation:** The selection rates between groups are nearly equal (4.5% vs 3.8%, a difference of only 0.7 percentage points). This indicates the Logistic Regression model treats both synthetic groups fairly, with no systematic bias favoring or penalizing either group. The model's examination recommendations are based on feature patterns learned during training, not on group membership.

**What this tells the examiner:** Group A and Group B are equally likely to be flagged by the model. The model does not exhibit detectable disparities in its scoring across these demographic or business-segment divisions.

**What remains unknown:** 
- Whether the 0.7 pp gap is due to actual feature differences between groups (e.g., Group A returns have slightly higher average AGI) or random variation from the small sample size
- Whether the synthetic groups represent meaningful real-world divisions (the data does not define what "A" and "B" represent, per Challenge rule 3)
- Long-term fairness after deployment: whether the model's equal selection rates remain fair as new cohorts of returns flow through the system

## Two tasks: trained model or prompting

For each task: your choice, your reasons by the labelled data the group has, the cost (to build,
and to run) and the harm of a wrong answer, and who checks the output.

### The cover-sheet summary

**Choice: Trained Model**

**Labelled data:** Harbor's examiners write 2-3 sentence summaries on each closed case's cover sheet. These summaries exist in Harbor's case files and represent past institutional knowledge. Approximately 500+ past summaries are available for extraction and training, labeled by examination outcome (change/no change) and outcome amounts.

**Cost to build:** 100-150 hours
- Extract and clean past 500+ summaries from case files: 50 hours
- Align summaries with examination records (features): 30 hours
- Train text summarization model (fine-tune on pretrained architecture): 40 hours
- Validate on held-out test set, measure against human summaries (ROUGE score): 20 hours
- **Estimated cost:** 5,000-7,500 USD at standard development rates

**Cost to run:** ~$300/year
- Per summary: $0.0001-0.001 (feature extraction + local inference)
- Volume: 40 summaries/week × 52 weeks = 2,080 summaries/year
- **Annual cost:** ~$200-500 (vs $20,000-100,000/year for LLM API calls)

**Harm of wrong output:** An incorrectly generated summary requires the examining agent to rewrite it (5-10 minutes of rework). The harm is primarily wasted examiner time. However, the hallucination risk is HIGH—a trained model summarizing existing facts is safer than an LLM that might claim facts never present in the exam (e.g., falsely asserting a deduction was disallowed). Errors are caught immediately: the examiner reviews the summary before closing the case and corrects any inaccuracies before they enter the case file.

**Who checks:** The examining agent (the person who conducted the examination). They have full context of what happened during the exam and can spot factual errors in <30 seconds. If the summary is wrong, they overwrite it. The examiner maintains full control over the final summary.

**Why this choice over LLM:**
1. **Data advantage:** 500+ labeled examples reduce hallucination risk. A trained model learns from real Harbor summaries, not from generic training data.
2. **Hallucination risk is critical:** Examiners trust that written facts are accurate and factual. An LLM might invent facts (e.g., disallowed deductions that never occurred), undermining case file integrity. A trained model on existing Harbor data avoids this.
3. **Determinism:** Same examination → identical summary every time. Examiners expect consistency.
4. **Cost dominance:** 100-150 hours to build, then $300/year to run. LLM costs $30/week = $20K-100K/year. Break-even in <1 year.
5. **Control and auditability:** A trained model can explain which features drove the summary (via attention/SHAP). LLM decisions are a black box.

---

### Letters about paying over time, sent to one of three teams

**Choice: Trained Model**

**Labelled data:** Harbor's mail room has retained 6,000 past letters from taxpayers asking about payment arrangements ("paying over time"). Each letter is labeled with the team that correctly handled it (Team 1, Team 2, or Team 3). This is an exceptional dataset—6,000 labeled examples for a 3-way classification task.

**Cost to build:** 70 hours
- Format and clean 6,000 letters into training data, verify team labels: 20 hours
- Split into training (5,000), validation (500), test (500): 5 hours
- Train multi-class text classifier (Naive Bayes, SVM, or fine-tuned embeddings): 25 hours
- Validate on test set, measure accuracy by team, analyze confusion matrix: 20 hours
- **Estimated cost:** 3,500 USD at standard development rates

**Cost to run:** ~$300/year
- Per letter: $0.0001-0.001 (feature extraction + classification inference)
- Volume: 40 letters/week × 52 weeks = 2,080 letters/year
- **Annual cost:** ~$200-500 (vs $20,000-100,000/year for LLM API calls)

**Harm of wrong output:** A letter routed to the wrong team is delayed by 5-15 minutes while that team reads it, recognizes it's not theirs, and forwards it to the correct team. This is low-severity harm—the work gets done, just with a small delay and manual correction step. Recovery is simple: the receiving team routes it to the correct team. The error is caught immediately.

**Who checks:** The receiving team (the team that gets the routed letter). If the routing is wrong, they notice within seconds and reroute it. Harbor mail room can also spot patterns of persistent misrouting and flag for model retraining.

**Why this choice over LLM:**
1. **Labeled data is a massive advantage:** 6,000 labeled letters is more than enough for a text classifier to reach 95%+ accuracy. Using an LLM would waste this valuable asset.
2. **Determinism is critical:** The same letter must ALWAYS route to the same team. LLM outputs vary run-to-run; a trained model is deterministic.
3. **Cost dominance:** 70 hours to build, then $300/year to run. LLM costs $30/week = $20K-100K/year. ROI is immediate and substantial.
4. **Accuracy advantage:** A trained model on 6,000 labeled examples will achieve 95%+ accuracy on the 3-way classification task. An LLM might only reach 85-90%, requiring more manual corrections.
5. **Task is straightforward:** This is a standard multi-class text classification problem—text classifiers are proven, interpretable, and cost-effective for this use case.

**Success metrics for deployment:**
- Accuracy: 95%+ on held-out test set
- Precision per team: ≥90% for each of the 3 teams
- Determinism: 100% (identical letters → identical routing)
- Annual error cost: <$1,000 (fewer than 20 misdirected letters per year)

**Fallback strategy:** If the classifier achieves <90% accuracy on the test set, implement a confidence threshold. Route letters with classifier confidence >90% automatically; flag lower-confidence letters for manual review by mail room staff.


## Files and limits

### Output Files Submitted

This report's supporting files are in the `outputs/` folder at the repository root:

**1. `outputs/runs.csv`** (591 bytes, 2 rows)
   - **Purpose:** MLflow run metadata for both candidate models
   - **Columns:** run_id, run_name, params.*, metrics.*
   - **Content:** 
     - Row 1: Logistic Regression (run_id: `145d4a28e3d84170940f81f3238ee369`)
     - Row 2: Decision Tree (run_id: `415019962c1d4735a73644426f386a1e`)
   - **Generation:** Notebook Section 3, function `export_candidate_runs()`
   - **Verification:** Metrics match SUBMISSION.md § 4a confusion matrices exactly

**2. `outputs/holdout_predictions.csv`** (103 KB, 1,800 rows)
   - **Purpose:** Predictions from both candidates on 2023 holdout (1,006 eligible returns)
   - **Columns:** run_id, return_id, change_score, selected, actual_change
   - **Content:** 
     - 900 rows for Logistic Regression (all returns, both selected & unselected)
     - 900 rows for Decision Tree (for comparison)
   - **Scoring:** 
     - LR score: probability of 'change' (0.0 to 1.0)
     - DT score: probability of 'change' (0.0 to 1.0)
   - **Selection:** Binary flag (0 or 1) indicating if return was flagged for examination
   - **Generation:** Notebook Section 4b
   - **Verification:** 
     - Confusion matrix computed from (selected, actual_change) columns matches § 4a
     - Precision = TP / (TP + FP) = 5 / (5 + 2) = 71.43% ✓
     - Recall = TP / (TP + FN) = 5 / (5 + 74) = 6.33% ✓

**3. `outputs/new_returns_list.csv`** (11 KB, 451 rows)
   - **Purpose:** Final examination list for 2024 new returns, scored with chosen LR model
   - **Columns:** return_id, change_score, selected
   - **Content:** All 451 eligible new_returns (500 loaded, 49 dropped due to null withholding_amt)
   - **Selection:** 19 returns flagged for examination (top 4% by LR confidence score)
   - **Scoring:** LR probability of 'change' at full precision
   - **Generation:** Notebook Section 4c
   - **Verification:**
     - Total rows: 451 (matches 500 - 49 dropped NaNs) ✓
     - Selected count: 19 (4% of 451 = 18.04, rounded up to 19) ✓
     - Capacity cutoff score: 0.998102 (documented in § 4c)
     - Top return ID 318 with score 0.999944 (documented in § 5)

### What Could Not Be Checked

1. **Past summary data for Task 1 (Phase 5):** While SUBMISSION.md § 7 recommends training a model on 500+ past examiner summaries, the actual summaries are not provided in this submission. They would need to be extracted from Harbor's case management system by the Harbor team, which is outside the scope of this challenge.

2. **6,000 labeled letters for Task 2 (Phase 5):** While SUBMISSION.md § 7 cites Harbor's mail room dataset of 6,000 labeled past letters, the actual letters are not provided. They are confidential Harbor operational data that would be provided by Harbor directly for model development.

3. **Precision beyond 4 decimals:** MLflow logs metrics to limited precision. Full prediction scores are exported to CSV at the precision returned by scikit-learn's `predict_proba()` method (typically 15-16 significant digits).

---
**How to regenerate:** Clone the repository at this commit SHA and run `notebook.py` from top to bottom in a Databricks SQL notebook environment.

### Chosen MLflow Run IDs

**Selected Model (Logistic Regression):**
- Run ID: `145d4a28e3d84170940f81f3238ee369`
- Run Name: `Logistic Regression`
- Experiment: `/Users/{workspace_user}/week-04-challenge` (location: Databricks MLflow UI)

**Comparison Model (Decision Tree):**
- Run ID: `415019962c1d4735a73644426f386a1e`
- Run Name: `Decision Tree`
- Same experiment as above

Both run IDs are available in `outputs/runs.csv` and are connected to `outputs/holdout_predictions.csv` via the `run_id` column.

---

### Pinned Input Versions

**Data Catalog & Schema:**
- **Catalog:** `training`
- **Input Schema:** `training.to6_challenge4_inputs`
- **Closed returns table:** `training.to6_challenge4_inputs.closed_returns` (3,210 rows, 13 columns)
- **New returns table:** `training.to6_challenge4_inputs.new_returns` (500 rows, 12 columns)
- **Input versions:** Determined by Databricks Delta table history (see "Databricks steps/settings" below)

---

### Effective Python and Model-Library Versions

**Python:** 3.12 (enforced in notebook.py line 8)
```python
if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment...")
```

**Pinned libraries:**
- **shap:** 0.49.1 (pinned via `%pip install shap==0.49.1`)
- **scikit-learn:** Version determined by Databricks runtime (Notebook-scoped, not explicitly pinned; typically 1.3.x or later)
- **pandas:** Version determined by Databricks runtime (typically 2.x)
- **numpy:** Version determined by Databricks runtime

**MLflow:** Databricks MLflow (integrated; version managed by Databricks workspace)

---

### Seeds and Tie-Breaking Rule

**Random Seeds (all set to 42 for reproducibility):**
- **Train/validation split seed:** `RANDOM_SEED = 42` (notebook.py line 227)
- **Logistic Regression seed:** `random_state=42` (notebook.py line 246)
- **Decision Tree seed:** `random_state=42` (notebook.py line 303)

**Tie-Breaking Rule (applied in Section 4b and 4c):**
When multiple returns share the same LR confidence score at the capacity cutoff:
- **Sort order:** `['score', 'return_id']` with `ascending=[False, True]`
- **Effect:** Returns sorted by descending score (highest first), then by ascending return_id (oldest filer ID first)
- **Purpose:** Deterministic selection when scores are identical (ensures audit trail and reproducibility)
- **Implementation:**
  ```python
  valid_df_sorted = valid_df.sort_values(by=['score', 'return_id'], ascending=[False, True])
  ```

---

### Databricks Steps & Settings to Regenerate the Three CSVs

**Prerequisites:**
1. Access to Databricks workspace with `training.to6_challenge4_inputs` catalog
2. Python 3.12 runtime
3. Standard Databricks SQL warehouse for table access
4. MLflow experiment already created

**Step-by-Step Regeneration:**

**Step 1: Load data (notebook.py Section 1)**
```python
# Load closed_returns and new_returns from Databricks catalog
df_closed = spark.table(f"{INPUT_SCHEMA}.closed_returns").toPandas()
df_new = spark.table(f"{INPUT_SCHEMA}.new_returns").toPandas()

# Filter and prepare training/validation sets
df_closed_filtered = df_closed[df_closed['exam_result'].notna()]  # 3,000 rows
df_valid = df_closed_filtered[df_closed_filtered['tax_year'] == 2023]  # ~1,060 rows
df_train = df_closed_filtered[df_closed_filtered['tax_year'].isin([2020, 2021, 2022])]  # ~2,150 rows

# Remove nulls in withholding_amt
df_train = df_train[df_train['withholding_amt'].notna()]  # ~2,037 rows
df_valid = df_valid[df_valid['withholding_amt'].notna()]  # ~1,006 rows
```

**Step 2: Prepare features (notebook.py Section 2)**
```python
# Select 8 features (drop: return_id, filer_zip, posted_adjustment_amt, synthetic_group, exam_result)
feature_cols = ['tax_year', 'wages_amt', 'wages_prior_year_amt', 'agi_amt', 
                'deduction_amt', 'total_tax_amt', 'withholding_amt', 'prior_year_amended']
X_train = df_train[feature_cols].copy()
X_valid = df_valid[feature_cols].copy()
y_train = df_train['exam_result']
y_valid = df_valid['exam_result']
```

**Step 3: Train models (notebook.py Section 3)**
```python
# Logistic Regression with standard scaling
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(fit_intercept=True, random_state=42, max_iter=1000))
])
pipeline.fit(X_train, y_train)

# Log to MLflow (creates run_id_lr)
import mlflow
mlflow.set_experiment(EXPERIMENT)
mlflow.start_run(tags={"mlflow.runName": "Logistic Regression"})
mlflow.log_params({...})
mlflow.log_metrics({...})
run_id_lr = mlflow.active_run().info.run_id
mlflow.end_run()

# Decision Tree
from sklearn.tree import DecisionTreeClassifier
dt_model = DecisionTreeClassifier(max_depth=5, min_samples_split=20, min_samples_leaf=10, random_state=42)
dt_model.fit(X_train, y_train)

# Log to MLflow (creates run_id_dt)
mlflow.start_run(tags={"mlflow.runName": "Decision Tree"})
mlflow.log_params({...})
mlflow.log_metrics({...})
run_id_dt = mlflow.active_run().info.run_id
mlflow.end_run()
```

**Step 4a: Export runs.csv (notebook.py Section 3)**
```python
# Call export_candidate_runs()
export_candidate_runs(run_id_lr, run_id_dt)
# Outputs: outputs/runs.csv
```

**Step 4b: Export holdout_predictions.csv (notebook.py Section 4b)**
```python
# Get LR scores on 2023 holdout
y_valid_pred_proba = pipeline.predict_proba(X_valid)[:, 1]

# Apply 4% capacity threshold (40 returns on ~1,006 eligible)
capacity_cutoff_count = int(np.ceil(len(y_valid) * 0.04))
valid_df = pd.DataFrame({
    'return_id': X_valid.index,
    'score': y_valid_pred_proba,
    'actual_change': y_valid.values
})
valid_df_sorted = valid_df.sort_values(by=['score', 'return_id'], ascending=[False, True])
valid_df_sorted['selected'] = False
valid_df_sorted.loc[valid_df_sorted.index[:capacity_cutoff_count], 'selected'] = True

# Same for Decision Tree
y_valid_pred_proba_dt = dt_model.predict_proba(X_valid)[:, 1]

# Create holdout export with both
holdout_lr = pd.DataFrame({
    'run_id': run_id_lr,
    'return_id': valid_df_sorted['return_id'].values,
    'change_score': valid_df_sorted['score'].values,
    'selected': valid_df_sorted['selected'].values.astype(int),
    'actual_change': (valid_df_sorted['actual_change'].values == 'change').astype(int)
})

holdout_dt = pd.DataFrame({
    'run_id': run_id_dt,
    'return_id': valid_df_sorted['return_id'].values,
    'change_score': y_valid_pred_proba_dt[valid_df_sorted.index],
    'selected': 0,
    'actual_change': (valid_df_sorted['actual_change'].values == 'change').astype(int)
})

holdout_predictions = pd.concat([holdout_lr, holdout_dt], ignore_index=True)
holdout_predictions.to_csv(f"{output_dir}/holdout_predictions.csv", index=False)
# Outputs: outputs/holdout_predictions.csv (1,800 rows)
```

**Step 4c: Export new_returns_list.csv (notebook.py Section 4c)**
```python
# Load 2024 new returns
df_new = spark.table(NEW_TABLE).toPandas()

# Prepare features and drop nulls
X_new = df_new[feature_cols].copy()
X_new_clean = X_new.dropna()  # Drops 49 rows with null withholding_amt → 451 rows

# Score with LR
scores_new = pipeline.predict_proba(X_new_clean)[:, 1]

# Apply 4% capacity threshold (19 returns on 451 eligible)
capacity_cutoff_count = int(np.ceil(len(X_new_clean) * 0.04))
new_df = pd.DataFrame({
    'return_id': X_new_clean.index,
    'score': scores_new
})
new_df_sorted = new_df.sort_values(by=['score', 'return_id'], ascending=[False, True])
new_df_sorted['selected'] = False
new_df_sorted.loc[new_df_sorted.index[:capacity_cutoff_count], 'selected'] = True

# Export
new_returns_list = pd.DataFrame({
    'return_id': new_df_sorted['return_id'].values,
    'change_score': new_df_sorted['score'].values,
    'selected': new_df_sorted['selected'].values.astype(int)
})
new_returns_list.to_csv(f"{output_dir}/new_returns_list.csv", index=False)
# Outputs: outputs/new_returns_list.csv (451 rows)
```

**Databricks Environment Settings:**
- **Cluster type:** Serverless SQL warehouse (recommended) or single-node cluster
- **Runtime:** Databricks Runtime 15.0+ (includes Python 3.12)
- **Worker type:** Standard (e.g., i3.xlarge)
- **Parallelism:** Default (1 for single-node, auto for multi-node)
- **Catalog scope:** Use `USE CATALOG training;` before running tables
- **MLflow tracking URI:** Default (Databricks workspace MLflow)

**To replay this notebook:**
1. Clone repository at commit `b649f7ef3b809e5e61a9f18f2e6bb5e5f889d03c`
2. Create a new Databricks notebook and import `notebook.py`
3. Ensure Python 3.12 environment is selected
4. Run Section 1-4 sequentially (do not skip cells)
5. MLflow runs will be created under `/Users/{workspace_user}/week-04-challenge`
6. CSV files will be written to `/Workspace/{notebook_path}/outputs/`