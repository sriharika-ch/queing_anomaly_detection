
"""
evaluate_models.py
------------------
Evaluates the already-trained banking queue ML models.

This script:
1. Loads the existing dataset and saved models.
2. Recreates the original 70/15/15 data split.
3. Evaluates binary anomaly detection.
4. Evaluates multiclass anomaly classification.
5. Saves reports and confusion matrices.

It does NOT retrain or overwrite the models.
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score
)


# ------------------------------------------------
# 1. PATHS AND CONFIGURATION
# ------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

DATASET_FILE = PROJECT_DIR / "banking_queue_dataset.csv"
MODELS_DIR = PROJECT_DIR / "models"

BINARY_MODEL_FILE = MODELS_DIR / "binary_model.joblib"
TYPE_MODEL_FILE = MODELS_DIR / "type_model.joblib"
FEATURE_FILE = MODELS_DIR / "feature_columns.joblib"

RESULTS_DIR = PROJECT_DIR / "evaluation_results"
RESULTS_DIR.mkdir(exist_ok=True)

RANDOM_SEED = 42


# ------------------------------------------------
# 2. CHECK AND LOAD FILES
# ------------------------------------------------

print("\n" + "=" * 65)
print("BANKING QUEUE ANOMALY DETECTION - ML MODEL EVALUATION")
print("=" * 65)

required_files = [
    DATASET_FILE,
    BINARY_MODEL_FILE,
    TYPE_MODEL_FILE,
    FEATURE_FILE
]

for file_path in required_files:
    if not file_path.exists():
        raise SystemExit(f"ERROR: Required file not found: {file_path}")

df = pd.read_csv(DATASET_FILE)

binary_model = joblib.load(BINARY_MODEL_FILE)
type_model = joblib.load(TYPE_MODEL_FILE)
feature_columns = joblib.load(FEATURE_FILE)

print("\nAll existing files loaded successfully.")
print("Dataset records:", len(df))
print("Saved model features:", len(feature_columns))


# ------------------------------------------------
# 3. VALIDATE LABELS AND FEATURES
# ------------------------------------------------

df["is_anomaly"] = pd.to_numeric(
    df["is_anomaly"], errors="coerce"
)

df["anomaly_type"] = (
    df["anomaly_type"].astype(str).str.strip().str.upper()
)

if df["is_anomaly"].isna().any():
    raise SystemExit("ERROR: Invalid binary labels.")

df["is_anomaly"] = df["is_anomaly"].astype(int)

if not df["is_anomaly"].isin([0, 1]).all():
    raise SystemExit("ERROR: Binary labels must be 0 or 1.")

if not (
    (df["is_anomaly"] == 0) == (df["anomaly_type"] == "NONE")
).all():
    raise SystemExit("ERROR: Dataset labels are inconsistent.")

missing_features = [
    col for col in feature_columns if col not in df.columns
]

if missing_features:
    raise SystemExit(
        f"ERROR: Missing model features: {missing_features}"
    )

X = df[feature_columns].copy()

for column in feature_columns:
    X[column] = pd.to_numeric(X[column], errors="coerce")

X = X.replace([np.inf, -np.inf], np.nan)

y_binary = df["is_anomaly"]
y_type = df["anomaly_type"]

print("\nDATASET CLASS DISTRIBUTION")
print(y_binary.value_counts().sort_index())

print("\nANOMALY TYPE DISTRIBUTION")
print(y_type.value_counts())


# ------------------------------------------------
# 4. RECREATE ORIGINAL DATA SPLIT
# ------------------------------------------------

try:
    (
        X_train,
        X_temp,
        y_train,
        y_binary_temp,
        y_type_train,
        y_type_temp
    ) = train_test_split(
        X,
        y_binary,
        y_type,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=y_type
    )

    (
        X_validation,
        X_test,
        y_binary_validation,
        y_binary_test,
        y_type_validation,
        y_type_test
    ) = train_test_split(
        X_temp,
        y_binary_temp,
        y_type_temp,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=y_type_temp
    )

except ValueError as error:
    raise SystemExit(f"ERROR recreating test split: {error}")

print("\nDATA SPLIT RECREATED")
print("Training records:", len(X_train))
print("Validation records:", len(X_validation))
print("Testing records:", len(X_test))


# ------------------------------------------------
# 5. BINARY MODEL EVALUATION
# ------------------------------------------------

print("\n" + "=" * 65)
print("BINARY ANOMALY DETECTION MODEL")
print("=" * 65)

binary_predictions = binary_model.predict(X_test)

binary_accuracy = accuracy_score(
    y_binary_test,
    binary_predictions
)

binary_balanced_accuracy = balanced_accuracy_score(
    y_binary_test,
    binary_predictions
)

binary_report = classification_report(
    y_binary_test,
    binary_predictions,
    labels=[0, 1],
    target_names=["NORMAL", "ANOMALY"],
    zero_division=0,
    output_dict=True
)

binary_matrix = confusion_matrix(
    y_binary_test,
    binary_predictions,
    labels=[0, 1]
)

print(f"\nTest Accuracy: {binary_accuracy * 100:.2f}%")
print(
    "Balanced Accuracy:",
    f"{binary_balanced_accuracy * 100:.2f}%"
)

print("\nClassification Report:")
print(classification_report(
    y_binary_test,
    binary_predictions,
    labels=[0, 1],
    target_names=["NORMAL", "ANOMALY"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(binary_matrix)


# ------------------------------------------------
# 6. MULTICLASS MODEL EVALUATION
# ------------------------------------------------

print("\n" + "=" * 65)
print("ANOMALY TYPE CLASSIFICATION MODEL")
print("=" * 65)

test_anomaly_mask = y_binary_test == 1

X_type_test = X_test.loc[test_anomaly_mask]
y_type_test_anomaly = y_type_test.loc[test_anomaly_mask]

if len(X_type_test) == 0:
    raise SystemExit("ERROR: No anomalies in the test set.")

type_predictions = type_model.predict(X_type_test)

type_classes = list(type_model.classes_)

type_accuracy = accuracy_score(
    y_type_test_anomaly,
    type_predictions
)

type_balanced_accuracy = balanced_accuracy_score(
    y_type_test_anomaly,
    type_predictions
)

type_report = classification_report(
    y_type_test_anomaly,
    type_predictions,
    labels=type_classes,
    zero_division=0,
    output_dict=True
)

type_matrix = confusion_matrix(
    y_type_test_anomaly,
    type_predictions,
    labels=type_classes
)

print("\nAnomalous test records:", len(X_type_test))
print(f"Anomaly Type Accuracy: {type_accuracy * 100:.2f}%")
print(
    "Balanced Accuracy:",
    f"{type_balanced_accuracy * 100:.2f}%"
)

print("\nClassification Report:")
print(classification_report(
    y_type_test_anomaly,
    type_predictions,
    labels=type_classes,
    zero_division=0
))

print("\nConfusion Matrix:")
print(type_matrix)


# ------------------------------------------------
# 7. SAVE EVALUATION RESULTS
# ------------------------------------------------

pd.DataFrame(binary_report).transpose().to_csv(
    RESULTS_DIR / "binary_classification_report.csv"
)

pd.DataFrame(
    binary_matrix,
    index=["Actual_NORMAL", "Actual_ANOMALY"],
    columns=["Predicted_NORMAL", "Predicted_ANOMALY"]
).to_csv(RESULTS_DIR / "binary_confusion_matrix.csv")

pd.DataFrame(type_report).transpose().to_csv(
    RESULTS_DIR / "anomaly_type_classification_report.csv"
)

pd.DataFrame(
    type_matrix,
    index=[f"Actual_{c}" for c in type_classes],
    columns=[f"Predicted_{c}" for c in type_classes]
).to_csv(RESULTS_DIR / "anomaly_type_confusion_matrix.csv")

summary = {
    "binary_model": {
        "test_records": int(len(X_test)),
        "accuracy_percent": round(binary_accuracy * 100, 2),
        "balanced_accuracy_percent": round(
            binary_balanced_accuracy * 100, 2
        ),
        "macro_precision": round(
            binary_report["macro avg"]["precision"], 4
        ),
        "macro_recall": round(
            binary_report["macro avg"]["recall"], 4
        ),
        "macro_f1": round(
            binary_report["macro avg"]["f1-score"], 4
        )
    },
    "anomaly_type_model": {
        "test_records": int(len(X_type_test)),
        "accuracy_percent": round(type_accuracy * 100, 2),
        "balanced_accuracy_percent": round(
            type_balanced_accuracy * 100, 2
        ),
        "macro_precision": round(
            type_report["macro avg"]["precision"], 4
        ),
        "macro_recall": round(
            type_report["macro avg"]["recall"], 4
        ),
        "macro_f1": round(
            type_report["macro avg"]["f1-score"], 4
        )
    }
}

with open(
    RESULTS_DIR / "evaluation_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("\n" + "=" * 65)
print("EVALUATION COMPLETED")
print("=" * 65)

print("\nResults saved inside:")
print(RESULTS_DIR)

print("\nGenerated files:")
for file_path in sorted(RESULTS_DIR.iterdir()):
    print("-", file_path.name)
