from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import(
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
    classification_report,
    average_precision_score,
)

# 1. Configuration

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

TRAIN_DATA_PATH = DATA_DIR / "customer_churn_v2.csv"
EVAL_DATA_PATH = DATA_DIR / "customer_churn_evaluation.csv"

FEATURES = [
    "age",
    "monthly_bill",
    "tenure_months",
]

EVALUATION_SEED = 2026
N_CUSTOMERS = 1000

SELECTED_THRESHOLD = 0.45
MIN_PRECISION = 0.50

# 2. Load original development dataset

train_df = pd.read_csv(TRAIN_DATA_PATH)

X_train = train_df[FEATURES]
y_train = train_df["churn"]

# 3. Generate independent synthetic dataset

rng = np.random.default_rng(EVALUATION_SEED)

age = rng.integers(
    18, 66, size=N_CUSTOMERS
)

monthly_bill = rng.integers(
    50000, 500001, size=N_CUSTOMERS
)

tenure_months = rng.integers(
    1, 61, size=N_CUSTOMERS
)

logits = (
    -1.0
    + 0.000008 * (monthly_bill - 250000)
    - 0.4 * (tenure_months - 24)
    + 0.01 * (age - 40)
)

probabilities = 1 / (1 + np.exp(-logits))

churn = rng.binomial(1, probabilities)

eval_df = pd.DataFrame({
    "customer": [
        f"E{i:04d}"
        for i in range(1, N_CUSTOMERS + 1)
    ],
    "age": age,
    "monthly_bill": monthly_bill,
    "tenure_months": tenure_months,
    "churn": churn,
})

eval_df.to_csv(EVAL_DATA_PATH, index=False)

X_eval = eval_df[FEATURES]
y_eval = eval_df["churn"]

print("Training dataset:", len(train_df))
print("Independent evaluation dataset:", len(eval_df))

print("\nEvaluation class distribution:")
print(y_eval.value_counts())

print("\nEvaluation class percentage:")
print(y_eval.value_counts(normalize=True) * 100)

# 4. Define locked model configuration

model = Pipeline([
    ("Scaler", StandardScaler()),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        ),
    ),
])

# 5. Train final model

model.fit(X_train, y_train)

print("\nFinal model trained successfully!")

# 6. Generate independent predictions

eval_probabilities = model.predict_proba(
    X_eval
)[:, 1]

eval_predictions = (
    eval_probabilities >= SELECTED_THRESHOLD
).astype(int)

# 7. Calculate evaluation metrics

accuracy = accuracy_score(
    y_eval, eval_predictions
)

precision = precision_score(
    y_eval, eval_predictions,
    zero_division=0,
)

recall = recall_score(
    y_eval, eval_predictions,
    zero_division=0,
)

f1 = f1_score(
    y_eval, eval_predictions,
    zero_division=0,
)

f2 = fbeta_score(
    y_eval, eval_predictions,
    beta=2,
    zero_division=0,
)

ap = average_precision_score(
    y_eval, eval_probabilities
)

# 8. Display independent evaluation results

print("\nIndependent Evaluation Results:")
print("Model: Balanced Logistic Regression")
print(f"Threshold: {SELECTED_THRESHOLD:.2f}")

print(f"Accuracy: {accuracy:.2%}")
print(f"Precision: {precision:.2%}")
print(f"Recall: {recall:.2%}")
print(f"F1-score: {f1:.2%}")
print(f"F2-score: {f2:.2%}")
print(f"Average Precision: {ap:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_eval,
        eval_predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_eval,
        eval_predictions,
        labels=[0, 1],
    )
)

# 9. Compare OOF and independent evaluation

comparison = pd.DataFrame({
    "metrics": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "F2-score",
        "Average Precision",
    ],
    "oof_score": [
        0.6725,
        0.5050,
        0.7632,
        0.6078,
        0.6924,
        0.6433,
    ],
    "independent_score": [
        accuracy,
        precision,
        recall,
        f1,
        f2,
        ap,
    ],
})

comparison["difference_pp"] = (
    comparison["independent_score"]
    - comparison["oof_score"]
) * 100

print("\nOOF vs Independent Evaluation:")

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

# 10. Check experimental precision requirement

print("\nPrecision Requirement:")

if precision >= MIN_PRECISION:
    print("PASS: Minimum precision requirement met.")
else:
    print("FAIL: Minimum precision requirement not met.")

# 11. Evaluation summary

print("\nIndependent evaluation completed!")
print("Model configuration was not changed.")
print("Decision threshold was not changed.")
print("Evaluation dataset:", EVAL_DATA_PATH.name)
print("Results are based on synthetic data only.")