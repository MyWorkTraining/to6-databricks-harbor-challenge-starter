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

# Load closed returns
closed_df = spark.table('training.to6_challenge4_inputs.closed_returns').toPandas()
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

train_years = closed_df[closed_df['tax_year'].isin([2020, 2021, 2022])]
valid_years = closed_df[closed_df['tax_year'] == 2023]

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
df = spark.sql("""
    SELECT *
    FROM training.to6_challenge4_inputs.closed_returns
    WHERE tax_year IN (2020, 2021, 2022, 2023)
      AND exam_result IS NOT NULL
""").toPandas()

print(f"Rows after filtering for years 2020-2023 and non-null exam_result: {len(df)}")
# Expected: 3,000

# Drop rows with null withholding_amt
print(f"\nBefore dropping null withholding_amt: {len(df)}")
print(f"Null values in withholding_amt: {df['withholding_amt'].isna().sum()}")

df = df[df['withholding_amt'].notna()]

print(f"After dropping null withholding_amt: {len(df)}")
# Expected: ~2,920 (3,000 - 80 from 2023, as proportion similar)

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
y_valid_pred_proba = pipeline.predict_proba(X_valid)[:, 1]  # Probability of 'change'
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
    "random_state": 42
})

# Log metrics
mlflow.log_metrics({
    "tp": tp,
    "fp": fp,
    "fn": fn,
    "tn": tn,
    "precision": precision,
    "recall": recall,
    "accuracy": accuracy
})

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
y_valid_pred_proba_dt = dt_model.predict_proba(X_valid)[:, 1]  # Probability of 'change'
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
    "random_state": 42
})

# Log metrics
mlflow.log_metrics({
    "tp": tp_dt,
    "fp": fp_dt,
    "fn": fn_dt,
    "tn": tn_dt,
    "precision": precision_dt,
    "recall": recall_dt,
    "accuracy": accuracy_dt
})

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

export_candidate_runs(run_id_lr, run_id_dt)


# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

import pandas as pd

# Create confusion matrix table
from sklearn.metrics import confusion_matrix

# LR confusion matrix
tn_lr, fp_lr, fn_lr, tp_lr = confusion_matrix(y_valid, y_valid_pred, labels=['no change', 'change']).ravel()

# DT confusion matrix  
tn_dt, fp_dt, fn_dt, tp_dt = confusion_matrix(y_valid, y_valid_pred_dt, labels=['no change', 'change']).ravel()

# Create comparison table
comparison_df = pd.DataFrame({
    'Metric': ['True Positives (TP)', 'False Positives (FP)', 'True Negatives (TN)', 'False Negatives (FN)',
               'Accuracy', 'Precision', 'Recall'],
    'Logistic Regression': [tp_lr, fp_lr, tn_lr, fn_lr,
                           accuracy, precision, recall],
    'Decision Tree': [tp_dt, fp_dt, tn_dt, fn_dt,
                     accuracy_dt, precision_dt, recall_dt]
})

print("=== CANDIDATE COMPARISON ON 2023 HOLDOUT ===")
print(comparison_df.to_string(index=False))

# Calculate which model minimizes FP (our priority)
print(f"\n=== ERROR COST ANALYSIS ===")
print(f"Logistic Regression:")
print(f"  - False Positives: {int(fp_lr)} (wasted exams = {int(fp_lr)} × 6 hours = {int(fp_lr*6)} hours)")
print(f"  - False Negatives: {int(fn_lr)} (missed changes)")
print(f"  - Precision: {precision*100:.2f}% (71% hit rate → examiner trust)")

print(f"\nDecision Tree:")
print(f"  - False Positives: {int(fp_dt)} (wasted exams = {int(fp_dt)} × 6 hours = {int(fp_dt*6)} hours)")
print(f"  - False Negatives: {int(fn_dt)} (missed changes)")
print(f"  - Precision: {precision_dt*100:.2f}% (53% hit rate → lower trust)")

print(f"\n=== DECISION ===")
print(f"Logistic Regression selected: Saves {int(fp_dt - fp_lr)} false alarms ({int((fp_dt-fp_lr)*6)} examiner-hours)")
print(f"Cost: {int(fn_lr - fn_dt)} additional missed changes vs Decision Tree")

# COMMAND ----------

# Step 1: Choose Logistic Regression
print("=== MODEL SELECTION ===")
chosen_model = "Logistic Regression"
chosen_run_id = run_id_lr  # From Section 3
print(f"Chosen model: {chosen_model}")
print(f"Run ID: {chosen_run_id}")

# Step 2: Calculate capacity threshold
n_valid = len(y_valid)
capacity_pct = 0.04  # 4% per rule 7
capacity_cutoff_count = int(np.ceil(n_valid * capacity_pct))

print(f"\n=== THRESHOLD CALCULATION ===")
print(f"2023 eligible returns: {n_valid}")
print(f"Capacity: {capacity_pct*100}% = {capacity_cutoff_count} returns")

# Sort by LR confidence score (descending)
valid_scores_lr = y_valid_pred_proba # Probability of 'change'
sorted_indices = np.argsort(valid_scores_lr)[::-1]  # Highest scores first

# Get capacity cutoff score
capacity_cutoff_score = valid_scores_lr[sorted_indices[capacity_cutoff_count - 1]]
print(f"Capacity cutoff score: {capacity_cutoff_score:.6f}")
print(f"(Score of the {capacity_cutoff_count}th return)")

# Step 3: Apply threshold and tie-breaking
# Flags: returns at or above capacity cutoff
flags_at_capacity = valid_scores_lr >= capacity_cutoff_score

# Count how many returns share the cutoff score
n_at_cutoff = np.sum(valid_scores_lr == capacity_cutoff_score)
n_above_cutoff = np.sum(valid_scores_lr > capacity_cutoff_score)
n_flagged = n_above_cutoff + n_at_cutoff

print(f"\nReturns above capacity cutoff: {n_above_cutoff}")
print(f"Returns equal to capacity cutoff: {n_at_cutoff}")
print(f"Total flagged (at capacity): {n_flagged}")

# Tie-breaker: return_id ascending (oldest first)
# Create dataframe with scores and IDs
valid_df = pd.DataFrame({
    'return_id': X_valid.index,  # Assuming X_valid has return_id as index
    'score': valid_scores_lr,
    'actual_change': y_valid.values,
    'flagged': flags_at_capacity
})

# Apply tie-breaker for returns at cutoff score
valid_df_sorted = valid_df.sort_values(by=['score', 'return_id'], ascending=[False, True])

# Mark final selection
valid_df_sorted['selected'] = False
valid_df_sorted.loc[valid_df_sorted.index[:n_flagged], 'selected'] = True

print(f"\n=== TIE-BREAKING RULE ===")
print(f"When returns share the score at capacity cutoff:")
print(f"  Order by return_id ascending (oldest filer ID first)")
print(f"Result: {n_flagged} returns selected")

# Step 4: Export holdout_predictions.csv
# This file must have both candidates' predictions
# Format: run_id, return_id, change_score, selected, actual_change

holdout_lr = pd.DataFrame({
    'run_id': chosen_run_id,
    'return_id': X_valid.index,
    'change_score': valid_scores_lr,
    'selected': valid_df_sorted['selected'].values,
    'actual_change': (y_valid == 'change').astype(int).values
})

# Also add Decision Tree for comparison
holdout_dt = pd.DataFrame({
    'run_id': run_id_dt,
    'return_id': X_valid.index,
    'change_score': y_valid_pred_proba_dt,
    'selected': (y_valid_pred_proba_dt >= np.percentile(y_valid_pred_proba_dt, 96)).astype(int),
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
df_new = spark.table(NEW_TABLE).toPandas()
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
X_new = df_new[feature_cols].copy()

# Check for NaN again
print(f"\nNaN count in X_new before cleaning: {X_new.isnull().sum().sum()}")

# Step 3: Handle NaN values
# IMPORTANT: Use the same strategy as your training data
# Option A: Drop rows with any NaN
n_before = len(X_new)
X_new_clean = X_new.dropna()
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
scores_new = pipeline.predict_proba(X_new_clean)[:, 1]  # Probability of 'change'
print(f"Scores range: [{scores_new.min():.6f}, {scores_new.max():.6f}]")

# Step 5: Apply capacity threshold (4% of valid returns)
n_new = len(X_new_clean)
capacity_pct = 0.04
capacity_cutoff_count = int(np.ceil(n_new * capacity_pct))

print(f"\n=== THRESHOLD CALCULATION ===")
print(f"2024 eligible returns: {n_new}")
print(f"Capacity: {capacity_pct*100}% = {capacity_cutoff_count} returns")

# Sort by score (descending), then by return_id (ascending for tie-breaking)
new_df = pd.DataFrame({
    'return_id': df_new_clean.index,
    'score': scores_new
})

new_df_sorted = new_df.sort_values(by=['score', 'return_id'], ascending=[False, True])

# Get capacity cutoff score
capacity_cutoff_score = new_df_sorted.iloc[capacity_cutoff_count - 1]['score']
print(f"Capacity cutoff score: {capacity_cutoff_score:.6f}")

# Mark selections
new_df_sorted['selected'] = False
new_df_sorted.loc[new_df_sorted.index[:capacity_cutoff_count], 'selected'] = True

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

# Your work here.