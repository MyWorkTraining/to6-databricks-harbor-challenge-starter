# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "shap==0.49.1",
# ]
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT COUNT(*) FROM training.to6_challenge4_inputs.new_returns

# COMMAND ----------

from pathlib import Path
import json

# This notebook's own folder, found when the cell runs: no path is typed, so none is saved.
notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
task_root = Path("/Workspace" + notebook_path).parent
assert (task_root / "CHALLENGE.md").is_file(), "Check the Git folder path"
practice_result = spark.sql("SELECT 1 AS connection_check").first().asDict()
assert practice_result == {"connection_check": 1}
(task_root / "outputs").mkdir(exist_ok=True)
(task_root / "outputs/connection-practice.json").write_text(
    json.dumps(practice_result) + "\n", encoding="utf-8"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

import pandas as pd

# Pinned input versions (Delta time travel; see each table's History in Catalog Explorer).
# Every read of the two supplied tables in this notebook uses these versions.
CLOSED_VERSION = 34
NEW_VERSION = 13

def read_closed():
    return spark.read.option("versionAsOf", CLOSED_VERSION).table(CLOSED_TABLE)

def read_new():
    return spark.read.option("versionAsOf", NEW_VERSION).table(NEW_TABLE)

print(f"Inputs pinned: {CLOSED_TABLE} v{CLOSED_VERSION}, {NEW_TABLE} v{NEW_VERSION}")

# Load closed returns
closed_df = read_closed().toPandas()
print(f"Total rows in closed_returns: {len(closed_df)}")
print(f"Columns: {list(closed_df.columns)}")
print(f"Data types:\n{closed_df.dtypes}")
print(f"Null values:\n{closed_df.isnull().sum()}")

# COMMAND ----------

label_counts = closed_df['exam_result'].value_counts()
print("Exam result distribution (all rows):")
print(label_counts)
print(f"\nTotal rows with non-null exam_result: {closed_df['exam_result'].notna().sum()}")
print(f"Rows with null exam_result: {closed_df['exam_result'].isna().sum()}")

# COMMAND ----------

# Group by tax year
print("Distribution by tax year:")
year_groups = closed_df.groupby('tax_year')['exam_result'].value_counts().unstack(fill_value=0)
print(year_groups)

# COMMAND ----------

# Only returns with a closed result count (rule 4): an empty exam_result is neither outcome.
with_result = closed_df[closed_df['exam_result'].notna()]
train_years = with_result[with_result['tax_year'].isin([2020, 2021, 2022])]
valid_years = with_result[with_result['tax_year'] == 2023]

empty = closed_df[closed_df['exam_result'].isna()]
print(f"Left out, no closed result: {len(empty)} rows "
      f"({empty['tax_year'].value_counts().sort_index().to_dict()})")

print(f"\nTraining data (2020-2022): {len(train_years)} rows")
print(f"  - change: {(train_years['exam_result'] == 'change').sum()}")
print(f"  - no change: {(train_years['exam_result'] == 'no change').sum()}")

print(f"\nValidation data (2023): {len(valid_years)} rows")
print(f"  - change: {(valid_years['exam_result'] == 'change').sum()}")
print(f"  - no change: {(valid_years['exam_result'] == 'no change').sum()}")

# COMMAND ----------

# For 2023 holdout (what we'll evaluate candidates on)
valid_2023 = closed_df[closed_df['tax_year'] == 2023]
valid_2023_eligible = valid_2023[valid_2023['exam_result'].notna()]

# Majority class
majority_class = valid_2023_eligible['exam_result'].value_counts().idxmax()
majority_count = valid_2023_eligible['exam_result'].value_counts().max()
total_eligible = len(valid_2023_eligible)

baseline_accuracy = majority_count / total_eligible

print(f"2023 eligible returns (validation set): {total_eligible}")
print(f"Majority class: {majority_class}")
print(f"Majority count: {majority_count}")
print(f"Baseline accuracy (all predictions = majority class): {baseline_accuracy:.1%}")

# COMMAND ----------

# Check for data quality issues
print("Data quality check:")
print(f"Missing values by column:")
print(closed_df.isnull().sum())

# Check if any features are problematic
numeric_cols = closed_df.select_dtypes(include=['int64', 'float64']).columns
for col in numeric_cols:
    if col not in ['return_id', 'tax_year']:
        print(f"\n{col}:")
        print(f"  Range: {closed_df[col].min()} to {closed_df[col].max()}")
        print(f"  Nulls: {closed_df[col].isnull().sum()}")
        print(f"  Zeros: {(closed_df[col] == 0).sum()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Load from Databricks
df = (read_closed()  # pinned to CLOSED_VERSION
      .where("tax_year IN (2020, 2021, 2022, 2023) AND exam_result IS NOT NULL")
      .toPandas())

print(f"Rows after filtering for years 2020-2023 and non-null exam_result: {len(df)}")
# Expected: 3,000

# Index by the real return ID (kept as a column too), so every export joins on return_id.
df = df.sort_values('return_id', kind='mergesort').set_index('return_id', drop=False)
df.index.name = None

# Empty withholding: keep the row, flag it, and fill the amount with 0.
# The flag keeps "no amount in the extract" (1) apart from a true $0 withheld (0).
def prepare_features(frame):
    out = frame.copy()
    out['withholding_missing'] = out['withholding_amt'].isna().astype(int)
    out['withholding_amt'] = out['withholding_amt'].fillna(0.0)
    return out

print(f"Empty withholding_amt (flagged, not dropped): {df['withholding_amt'].isna().sum()}")
print(f"True zero withholding_amt: {(df['withholding_amt'] == 0).sum()}")
df = prepare_features(df)

# Split by year (training vs validation)
df_train_full = df[df['tax_year'].isin([2020, 2021, 2022])]
df_valid = df[df['tax_year'] == 2023]

print(f"\nTraining set (2020-2022): {len(df_train_full)} rows")
print(f"Validation set (2023): {len(df_valid)} rows")

# Select features
feature_cols = [
    'tax_year',
    'wages_amt',
    'wages_prior_year_amt',
    'agi_amt',
    'deduction_amt',
    'total_tax_amt',
    'withholding_amt',
    'withholding_missing',
    'prior_year_amended'
]

X_train = df_train_full[feature_cols]
y_train = df_train_full['exam_result']

X_valid = df_valid[feature_cols]
y_valid = df_valid['exam_result']

print(f"\nX_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"X_valid shape: {X_valid.shape}")
print(f"y_valid shape: {y_valid.shape}")

# Step 4.5: Verify label distribution
print(f"\nTraining label distribution:")
print(y_train.value_counts())

print(f"\nValidation label distribution:")
print(y_valid.value_counts())

# Check for data quality
print(f"\nData quality check:")
print(f"X_train has NaN: {X_train.isna().sum().sum()}")
print(f"X_valid has NaN: {X_valid.isna().sum().sum()}")
print(f"y_train has NaN: {y_train.isna().sum()}")
print(f"y_valid has NaN: {y_valid.isna().sum()}")

# Document random seed for reproducibility
RANDOM_SEED = 42  # Fixed seed for reproducible train/test splits
print(f"\nRandom seed set to: {RANDOM_SEED}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# Your work here.
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(fit_intercept=True, random_state=42, max_iter=1000))
])
# Fit on training data
pipeline.fit(X_train, y_train)

# Get predictions on validation set
# classes_ sorts alphabetically (['change', 'no change']), so pick the 'change' column by name.
CHANGE_COL_LR = list(pipeline.classes_).index('change')
y_valid_pred_proba = pipeline.predict_proba(X_valid)[:, CHANGE_COL_LR]  # Probability of 'change'
y_valid_pred = pipeline.predict(X_valid)  # Binary predictions (0 or 1)

# COMMAND ----------

from sklearn.metrics import confusion_matrix, precision_score, recall_score, accuracy_score

tn, fp, fn, tp = confusion_matrix(y_valid, y_valid_pred, labels=['no change', 'change']).ravel()
precision = precision_score(y_valid, y_valid_pred, pos_label='change')
recall = recall_score(y_valid, y_valid_pred, pos_label='change')
accuracy = accuracy_score(y_valid, y_valid_pred)

# COMMAND ----------

import mlflow

mlflow.set_experiment(EXPERIMENT)
mlflow.start_run(tags={"mlflow.runName": "Logistic Regression"})

# Log parameters
mlflow.log_params({
    "model_type": "logistic_regression",
    "scaling": "standard_scaler",
    "fit_intercept": True,
    "max_iter": 1000,
    "random_state": 42,
    "train_years": "2020-2022",
    "eval_year": "2023",
    "selection": "top 4 per 100 by change score, ties by return_id ascending"
})

# Metrics are logged in section 4, from this candidate's final capacity flags on 2023.

run_id_lr = mlflow.active_run().info.run_id
mlflow.end_run()
print(f"Logistic Regression run ID: {run_id_lr}")

# COMMAND ----------

from sklearn.tree import DecisionTreeClassifier

dt_model = DecisionTreeClassifier(
    max_depth=5,  # Limit depth to prevent overfitting
    min_samples_split=20,  # Require minimum samples per split
    min_samples_leaf=10,  # Require minimum samples per leaf
    random_state=42
)

# Fit directly on raw data
dt_model.fit(X_train, y_train)

# Get predictions on validation set
CHANGE_COL_DT = list(dt_model.classes_).index('change')
y_valid_pred_proba_dt = dt_model.predict_proba(X_valid)[:, CHANGE_COL_DT]  # Probability of 'change'
y_valid_pred_dt = dt_model.predict(X_valid)  # Binary predictions

# COMMAND ----------

tn_dt, fp_dt, fn_dt, tp_dt = confusion_matrix(y_valid, y_valid_pred_dt, labels=['no change', 'change']).ravel()
precision_dt = precision_score(y_valid, y_valid_pred_dt, pos_label='change')
recall_dt = recall_score(y_valid, y_valid_pred_dt, pos_label='change')
accuracy_dt = accuracy_score(y_valid, y_valid_pred_dt)

# COMMAND ----------

mlflow.set_experiment(EXPERIMENT)
mlflow.start_run(tags={"mlflow.runName": "Decision Tree"})

# Log parameters
mlflow.log_params({
    "model_type": "decision_tree",
    "max_depth": 5,
    "min_samples_split": 20,
    "min_samples_leaf": 10,
    "random_state": 42,
    "train_years": "2020-2022",
    "eval_year": "2023",
    "selection": "top 4 per 100 by change score, ties by return_id ascending"
})

# Metrics are logged in section 4, from this candidate's final capacity flags on 2023.

run_id_dt = mlflow.active_run().info.run_id
mlflow.end_run()
print(f"Decision Tree run ID: {run_id_dt}")

# COMMAND ----------

# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        print(run)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)        
    print(rows)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------

# export_candidate_runs(run_id_lr, run_id_dt) is called in section 4, right after both runs'
# metrics are logged from their final capacity flags.


# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

import numpy as np
import pandas as pd

# Both candidates are judged on their FINAL flags: the 2023 list read at the group's capacity
# (rule 7), not predict()'s default 0.5 threshold.
n_valid = len(y_valid)
capacity_pct = 0.04  # 4 returns for every 100 scored
capacity_cutoff_count = int(np.ceil(n_valid * capacity_pct))

# Rank by change score (highest first), break ties by return_id ascending, and flag exactly the
# capacity count. Flags are written back by row position, so they stay aligned with X_valid.
def capacity_flags(return_ids, scores, capacity_count):
    scores = np.asarray(scores, dtype=float)
    order = pd.DataFrame({'return_id': list(return_ids), 'score': scores, 'pos': np.arange(len(scores))})
    order = order.sort_values(['score', 'return_id'], ascending=[False, True], kind='mergesort')
    selected = np.zeros(len(scores), dtype=int)
    selected[order['pos'].values[:capacity_count]] = 1
    cutoff = float(order['score'].iloc[capacity_count - 1])
    stats = {'batch_size': len(scores), 'capacity': capacity_count, 'cutoff_score': cutoff,
             'n_above': int((scores > cutoff).sum()), 'n_equal': int((scores == cutoff).sum()),
             'n_flagged': int(selected.sum())}
    return selected, stats

def final_flag_metrics(selected, actual):
    tp_ = int(((selected == 1) & (actual == 1)).sum())
    fp_ = int(((selected == 1) & (actual == 0)).sum())
    fn_ = int(((selected == 0) & (actual == 1)).sum())
    tn_ = int(((selected == 0) & (actual == 0)).sum())
    return {'tp': tp_, 'fp': fp_, 'fn': fn_, 'tn': tn_,
            'precision': tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0,
            'recall': tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0,
            'accuracy': (tp_ + tn_) / len(actual),
            'n_flagged': int(selected.sum())}

actual_valid = (y_valid == 'change').astype(int).values
selected_lr, stats_lr = capacity_flags(X_valid.index, y_valid_pred_proba, capacity_cutoff_count)
selected_dt, stats_dt = capacity_flags(X_valid.index, y_valid_pred_proba_dt, capacity_cutoff_count)

final_metrics = {}
for name, sel, st in [('Logistic Regression', selected_lr, stats_lr), ('Decision Tree', selected_dt, stats_dt)]:
    m = final_flag_metrics(sel, actual_valid)
    m['capacity_cutoff_score'] = st['cutoff_score']
    final_metrics[name] = m

comparison_df = pd.DataFrame(final_metrics)
print(f"=== CANDIDATE COMPARISON ON 2023 HOLDOUT: FINAL FLAGS, {capacity_cutoff_count} of {n_valid} ===")
print(comparison_df.to_string())
print(f"\nBaseline to beat (all 'no change'): {(actual_valid == 0).mean():.1%} accuracy")

# The two errors the group asked about, from the same final flags.
print(f"\n=== THE TWO ERRORS ===")
for name, m in final_metrics.items():
    print(f"{name}:")
    print(f"  - No-change exams opened (FP): {m['fp']} (about {m['fp'] * 6} examiner-hours at 6 hours each)")
    print(f"  - Changed returns left unopened (FN): {m['fn']} (counted as missed in the yearly report)")

lr_m, dt_m = final_metrics['Logistic Regression'], final_metrics['Decision Tree']
print(f"\nAt the same capacity: no-change exams LR {lr_m['fp']} vs DT {dt_m['fp']}; "
      f"missed changes LR {lr_m['fn']} vs DT {dt_m['fn']}.")

# COMMAND ----------

# Step 1: Choose Logistic Regression
print("=== MODEL SELECTION ===")
chosen_model = "Logistic Regression"
chosen_run_id = run_id_lr  # From Section 3
print(f"Chosen model: {chosen_model}")
print(f"Run ID: {chosen_run_id}")

# Step 2: Capacity threshold and final flags (computed in the cell above)
print(f"\n=== THRESHOLD CALCULATION ===")
print(f"2023 eligible returns: {n_valid}")
print(f"Capacity: {capacity_pct*100}% = {capacity_cutoff_count} returns")

valid_scores_lr = y_valid_pred_proba  # Probability of 'change'
capacity_cutoff_score = stats_lr['cutoff_score']

print(f"\n=== CAPACITY CHECK ON 2023 (tie rule: return_id ascending) ===")
print(pd.DataFrame({'Logistic Regression': stats_lr, 'Decision Tree': stats_dt}).to_string())

# Step 3b: Log each candidate's metrics from its FINAL flags (not predict()'s 0.5 threshold),
# into its own run, then export runs.csv from what the runs recorded.
# final_metrics comes from the cell above, so the table there and the runs hold the same numbers.
for name, rid in [('Logistic Regression', run_id_lr), ('Decision Tree', run_id_dt)]:
    with mlflow.start_run(run_id=rid):
        mlflow.log_metrics(final_metrics[name])

print("\n=== METRICS LOGGED FROM FINAL 2023 FLAGS ===")
print(pd.DataFrame(final_metrics).to_string())

export_candidate_runs(run_id_lr, run_id_dt)

# Step 4: Export holdout_predictions.csv
# This file must have both candidates' predictions
# Format: run_id, return_id, change_score, selected, actual_change

holdout_lr = pd.DataFrame({
    'run_id': run_id_lr,
    'return_id': X_valid.index,
    'change_score': valid_scores_lr,
    'selected': selected_lr,
    'actual_change': (y_valid == 'change').astype(int).values
})

# Also add Decision Tree for comparison
holdout_dt = pd.DataFrame({
    'run_id': run_id_dt,
    'return_id': X_valid.index,
    'change_score': y_valid_pred_proba_dt,
    'selected': selected_dt,
    'actual_change': (y_valid == 'change').astype(int).values
})

# Combine and export
holdout_all = pd.concat([holdout_lr, holdout_dt], ignore_index=True)
holdout_all.to_csv(OUTPUTS / 'holdout_predictions.csv', index=False)

print(f"\n✓ Exported holdout_predictions.csv")
print(f"  Rows: {len(holdout_all)} ({len(holdout_lr)} LR + {len(holdout_dt)} DT)")
print(f"  Columns: {list(holdout_all.columns)}")

# COMMAND ----------

import numpy as np
import pandas as pd

# Step 1: Load new returns
print("=== LOAD 2024 NEW RETURNS ===")

# Load from Databricks table
df_new = read_new().toPandas()  # pinned to NEW_VERSION
df_new = df_new.sort_values('return_id', kind='mergesort').set_index('return_id', drop=False)
df_new.index.name = None
print(f"Total new returns: {len(df_new)}")
print(f"Columns: {list(df_new.columns)}")

# Check for missing values
print(f"\nMissing values by column:")
missing = df_new.isnull().sum()
print(missing[missing > 0])

# Step 2: Prepare features (same as validation set)
# Select the same feature columns used in training
feature_cols = X_train.columns.tolist()
print(f"\nFeatures to use: {feature_cols}")

# Create feature matrix
df_new = prepare_features(df_new)  # same empty-withholding flag as training
X_new = df_new[feature_cols].copy()

# Check for NaN again
print(f"\nNaN count in X_new before cleaning: {X_new.isnull().sum().sum()}")

# Step 3: Handle NaN values
# IMPORTANT: Use the same strategy as your training data
# No rows are dropped: an empty withholding amount is flagged, so all 500 returns are scored.
assert X_new.isnull().sum().sum() == 0, "Unexpected empty feature in the 2024 returns"
n_before = len(X_new)
X_new_clean = X_new
n_after = len(X_new_clean)
n_dropped = n_before - n_after

print(f"\nHandling NaN:")
print(f"  Before cleaning: {n_before} returns")
print(f"  After dropping NaN: {n_after} returns")
print(f"  Dropped: {n_dropped} returns")

# Keep track of which rows remain
valid_indices = X_new_clean.index
df_new_clean = df_new.loc[valid_indices].copy()

# Step 4: Score with pipeline
print(f"\n=== SCORING WITH LOGISTIC REGRESSION ===")
scores_new = pipeline.predict_proba(X_new_clean)[:, CHANGE_COL_LR]  # Probability of 'change'
print(f"Scores range: [{scores_new.min():.6f}, {scores_new.max():.6f}]")

# Step 5: Apply capacity threshold (4% of valid returns)
n_new = len(X_new_clean)
capacity_pct = 0.04
capacity_cutoff_count = int(np.ceil(n_new * capacity_pct))

print(f"\n=== THRESHOLD CALCULATION ===")
print(f"2024 eligible returns: {n_new}")
print(f"Capacity: {capacity_pct*100}% = {capacity_cutoff_count} returns")

# Sort by score (descending), then by return_id (ascending for tie-breaking)
selected_new, stats_new = capacity_flags(df_new_clean.index, scores_new, capacity_cutoff_count)
new_df_sorted = pd.DataFrame({
    'return_id': df_new_clean.index,
    'score': scores_new,
    'selected': selected_new
}).sort_values(by=['score', 'return_id'], ascending=[False, True], kind='mergesort')

capacity_cutoff_score = stats_new['cutoff_score']
print(f"Capacity check on 2024: {stats_new}")

n_selected = new_df_sorted['selected'].sum()
print(f"\n=== SELECTION ===")
print(f"Returns selected: {n_selected} out of {n_new} eligible")

# Step 6: Export new_returns_list.csv
new_returns_list = pd.DataFrame({
    'return_id': new_df_sorted['return_id'].values,
    'change_score': new_df_sorted['score'].values,
    'selected': new_df_sorted['selected'].values.astype(int)
})

#output_dir = "/dbfs/mnt/group/outputs"
#os.makedirs(output_dir, exist_ok=True)
new_returns_list.to_csv(f"{OUTPUTS}/new_returns_list.csv", index=False)

print(f"\n=== EXPORT ===")
print(f"Exported: outputs/new_returns_list.csv")
print(f"Rows: {len(new_returns_list)}")
print(f"Columns: {list(new_returns_list.columns)}")
print(f"\nTop 10 selected returns:")
print(new_returns_list[new_returns_list['selected'] == 1].head(10))

# Keep the sorted dataframe for Section 4d
# (we'll use new_df_sorted to identify the top return for explanation)

# COMMAND ----------

import pandas as pd

# FIRST: Define the pushes function (copied from Section 5)
try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")

def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# NOW use it:
print("=== TOP RETURN EXPLANATION ===")

# Get the top selected return (highest score)
top_selected = new_returns_list[new_returns_list['selected'] == 1].iloc[0]
top_return_id = top_selected['return_id']
top_score = top_selected['change_score']

print(f"Top return ID: {top_return_id}")
print(f"Model score: {top_score:.6f}")

# Get the actual feature values for this return
X_top_return = X_new_clean.loc[[top_return_id]]
print(f"\nFeatures for top return:")
print(X_top_return)

# Calculate feature pushes (how much each feature contributed)
pushes_df = pushes(pipeline, X_train, X_top_return)
print(f"\nFeature pushes (evidence of score):")
print(pushes_df)

# Get training data statistics for context
train_stats = X_train.describe().loc[['mean', 'std']].T
print(f"\nTraining set feature statistics:")
print(train_stats)

# Identify which features most influenced the score
top_features = pushes_df.head(3)
print(f"\nTop 3 features influencing score:")
for idx, row in top_features.iterrows():
    feature = row['feature']
    value = row['value']
    push = row['push']
    train_mean = train_stats.loc[feature, 'mean']
    deviation = value - train_mean
    print(f"  {feature}: {value:.2f} (mean: {train_mean:.2f}, dev: {deviation:+.2f}, push: {push:.3f})")

# Write explanation for SUBMISSION.md § 5
print(f"\n=== EXPLANATION FOR SUBMISSION.MD § 5 ===")
explanation = f"""
Return {top_return_id} scored {top_score:.4f} on the Logistic Regression model, 
ranking #{new_returns_list[new_returns_list['return_id'] == top_return_id].index[0] + 1} in the 2024 examination list. The model flagged this return 
because {top_features.iloc[0]['feature']} and {top_features.iloc[1]['feature']}, which deviated from population norms.
"""
print(explanation)
print("\n👉 Copy this to SUBMISSION.md § 5:")
print(explanation.strip())

# COMMAND ----------

print("=== GROUPS A vs B ANALYSIS ===")

# Get group labels for new returns
df_new_with_group = df_new_clean[['return_id', 'synthetic_group']].copy()
df_new_with_group['return_id'] = df_new_with_group.index

# Merge with selected list
new_with_group = new_returns_list.merge(
    df_new_with_group, 
    on='return_id',
    how='left'
)

print(f"\nMerged data (first 5):")
print(new_with_group.head())

# Calculate selection rates by group
print(f"\n=== SELECTION RATES BY GROUP ===")

for group in ['A', 'B']:
    group_data = new_with_group[new_with_group['synthetic_group'] == group]
    n_group = len(group_data)
    n_selected = group_data['selected'].sum()
    pct_selected = (n_selected / n_group * 100) if n_group > 0 else 0
    
    print(f"\nGroup {group}:")
    print(f"  Total returns: {n_group}")
    print(f"  Selected: {n_selected}")
    print(f"  Selection rate: {pct_selected:.1f}%")

# Calculate gap
group_a_data = new_with_group[new_with_group['synthetic_group'] == 'A']
group_b_data = new_with_group[new_with_group['synthetic_group'] == 'B']

n_a = len(group_a_data)
n_b = len(group_b_data)
n_a_selected = group_a_data['selected'].sum()
n_b_selected = group_b_data['selected'].sum()

pct_a = (n_a_selected / n_a * 100) if n_a > 0 else 0
pct_b = (n_b_selected / n_b * 100) if n_b > 0 else 0
gap = pct_a - pct_b

print(f"\n=== GAP ANALYSIS ===")
print(f"Group A selection rate: {pct_a:.1f}%")
print(f"Group B selection rate: {pct_b:.1f}%")
print(f"Gap (A - B): {gap:+.1f} percentage points")

# Interpretation
print(f"\n=== INTERPRETATION ===")
if abs(gap) < 2:
    interpretation = "The selection rates are nearly equal, suggesting the model treats both groups fairly."
elif gap > 0:
    interpretation = f"Group A has a {gap:.1f} pp higher selection rate, suggesting the model flags slightly more Group A returns."
else:
    interpretation = f"Group B has a {abs(gap):.1f} pp higher selection rate, suggesting the model flags slightly more Group B returns."

print(interpretation)

# Write for SUBMISSION.md § 6
print(f"\n=== EXPLANATION FOR SUBMISSION.MD § 6 ===")
group_comparison = f"""
On the 2024 new returns ({n_a} Group A, {n_b} Group B):
- Group A: {n_a_selected}/{n_a} selected ({pct_a:.1f}%)
- Group B: {n_b_selected}/{n_b} selected ({pct_b:.1f}%)
- Gap: {gap:+.1f} percentage points

{interpretation}
"""
print(group_comparison)
print("\n👉 Copy this to SUBMISSION.md § 6:")
print(group_comparison.strip())

# COMMAND ----------

# MAGIC %md
# MAGIC # Your work here.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# Your work here.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------

# Checks for SUBMISSION.md: baseline, capacity table, groups A and B on the 2023 holdout, versions.
import sys, sklearn, shap, mlflow, numpy

# Baseline: majority class learned on 2020-2022, accuracy measured on the 2023 holdout.
majority_train = y_train.value_counts().idxmax()
baseline_acc = (y_valid == majority_train).mean()
print(f"Baseline: majority class '{majority_train}' learned on 2020-2022 ({len(y_train)} eligible rows); "
      f"accuracy on 2023 ({len(y_valid)} eligible rows) = {baseline_acc:.4f}")

# Capacity check table, counted from the flags that were exported.
check = pd.DataFrame([
    {'candidate': 'Logistic Regression', 'batch': '2023 holdout', **stats_lr},
    {'candidate': 'Decision Tree', 'batch': '2023 holdout', **stats_dt},
    {'candidate': 'Logistic Regression (chosen)', 'batch': '2024 new returns', **stats_new},
])
assert check.loc[0, 'n_flagged'] == holdout_lr['selected'].sum()
assert check.loc[1, 'n_flagged'] == holdout_dt['selected'].sum()
assert check.loc[2, 'n_flagged'] == new_returns_list['selected'].sum()
print("\n=== CAPACITY CHECK TABLE ===")
print(check.to_string(index=False))
check.to_csv(OUTPUTS / 'check_table.csv', index=False)

# Groups A and B: the chosen candidate's final flags on the same eligible 2023 holdout.
groups_2023 = pd.DataFrame({'synthetic_group': df_valid.loc[X_valid.index, 'synthetic_group'].values,
                            'selected': selected_lr})
g = groups_2023.groupby('synthetic_group')['selected'].agg(scored='size', selected='sum')
g['rate_pct'] = (100 * g['selected'] / g['scored']).round(2)
print("\n=== GROUPS A AND B, 2023 HOLDOUT, CHOSEN CANDIDATE ===")
print(g.to_string())
print(f"Gap (higher rate minus lower): {g['rate_pct'].max() - g['rate_pct'].min():.2f} percentage points")

# Versions
print("\n=== VERSIONS ===")
for t, pinned in [(CLOSED_TABLE, CLOSED_VERSION), (NEW_TABLE, NEW_VERSION)]:
    latest = spark.sql(f"DESCRIBE HISTORY {t} LIMIT 1").first()['version']
    note = "" if latest == pinned else f" (table is now at v{latest}; this run still read v{pinned})"
    print(f"{t}: read at Delta version {pinned}{note}")
print(f"Python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, shap {shap.__version__}, "
      f"mlflow {mlflow.__version__}, pandas {pd.__version__}, numpy {numpy.__version__}")
print(f"Runs: LR {run_id_lr}, DT {run_id_dt}")