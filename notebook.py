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