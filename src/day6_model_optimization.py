
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
)


# ==================================================
# 1. Configuration
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "customer_churn_v2.csv"

RANDOM_STATE = 42
MIN_PRECISION = 0.50


# ==================================================
# 2. Load dataset
# ==================================================

df = pd.read_csv(DATA_PATH)

X = df[["age", "monthly_bill", "tenure_months"]]
y = df["churn"]


# ==================================================
# 3. Split dataset
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("Total dataset:", len(df))
print("Training data:", len(X_train))
print("Reserved test data:", len(X_test))


# ==================================================
# 4. Define model candidates
# ==================================================

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(max_iter=1000),
        ),
    ]),

    "Logistic Regression (Balanced)": Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
            ),
        ),
    ]),
}


# ==================================================
# 5. Cross-validation configuration
# ==================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

thresholds = np.linspace(0.10, 0.90, 17)

results = []
oof_predictions = {}
average_precision_results = []


# ==================================================
# 6. Generate OOF predictions
# ==================================================

for name, model in models.items():

    print(f"\nGenerating OOF predictions: {name}")

    probabilities = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
    )[:, 1]

    oof_predictions[name] = probabilities

    ap = average_precision_score(
        y_train,
        probabilities,
    )

    average_precision_results.append({
        "model": name,
        "average_precision": ap,
    })

    print("OOF predictions:", len(probabilities))
    print(f"Average precision: {ap:.4f}")


    # ==============================================
    # 7. Evaluate decision thresholds
    # ==============================================

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_train,
            predictions,
            labels=[0, 1],
        ).ravel()

        results.append({
            "model": name,
            "threshold": threshold,

            "accuracy": accuracy_score(
                y_train, predictions
            ),

            "precision": precision_score(
                y_train,
                predictions,
                zero_division=0,
            ),

            "recall": recall_score(
                y_train,
                predictions,
                zero_division=0,
            ),

            "f1": f1_score(
                y_train,
                predictions,
                zero_division=0,
            ),

            "f2": fbeta_score(
                y_train,
                predictions,
                beta=2,
                zero_division=0,
            ),

            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        })


# ==================================================
# 8. Display experiment results
# ==================================================

results_df = pd.DataFrame(results)

print("\nThreshold Evaluation Results:")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


# ==================================================
# 9. Default threshold comparison
# ==================================================

default_results = results_df[
    np.isclose(results_df["threshold"], 0.50)
]

print("\nDefault Threshold Comparison:")

print(
    default_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


# ==================================================
# 10. Apply minimum precision requirement
# ==================================================

eligible_results = results_df[
    results_df["precision"] >= MIN_PRECISION
]

eligible_results = eligible_results.sort_values(
    by=["f2", "precision", "recall"],
    ascending=False,
)

print("\nTop 5 Eligible Configurations:")

print(
    eligible_results.head(5).to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

if eligible_results.empty:
    raise RuntimeError(
        "No configuration meets the precision requirement."
    )


# ==================================================
# 11. Select best configuration
# ==================================================

best = eligible_results.iloc[0]

selected_model_name = best["model"]
selected_threshold = float(best["threshold"])

print("\nSelected Model Configuration:")

print("Model:", selected_model_name)
print(f"Threshold: {selected_threshold:.2f}")

print(f"Accuracy: {best['accuracy']:.2%}")
print(f"Precision: {best['precision']:.2%}")
print(f"Recall: {best['recall']:.2%}")
print(f"F1-score: {best['f1']:.2%}")
print(f"F2-score: {best['f2']:.2%}")


# ==================================================
# 12. Selected confusion matrix
# ==================================================

selected_probabilities = oof_predictions[
    selected_model_name
]

selected_predictions = (
    selected_probabilities >= selected_threshold
).astype(int)

print("\nSelected OOF Confusion Matrix:")

print(
    confusion_matrix(
        y_train,
        selected_predictions,
        labels=[0, 1],
    )
)


# ==================================================
# 13. Average precision comparison
# ==================================================

ap_df = pd.DataFrame(average_precision_results)

print("\nAverage Precision Comparison:")

print(
    ap_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


# ==================================================
# 14. Precision-recall curve
# ==================================================

plt.figure(figsize=(8, 6))

for name, probabilities in oof_predictions.items():

    precision, recall, _ = precision_recall_curve(
        y_train,
        probabilities,
    )

    ap = average_precision_score(
        y_train,
        probabilities,
    )

    plt.step(
        recall,
        precision,
        where="post",
        label=f"{name} (AP={ap:.3f})",
    )

plt.axhline(
    y=y_train.mean(),
    linestyle="--",
    label="Positive class prevalence",
)

plt.scatter(
    best["recall"],
    best["precision"],
    marker="o",
    s=80,
    label="Selected operating point",
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Out-of-Fold Precision-Recall Curve")

plt.xlim(0, 1.02)
plt.ylim(0, 1.05)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ==================================================
# 15. Threshold analysis
# ==================================================

selected_results = results_df[
    results_df["model"] == selected_model_name
]

plt.figure(figsize=(8, 6))

for metric in ["precision", "recall", "f1", "f2"]:

    plt.plot(
        selected_results["threshold"],
        selected_results[metric],
        marker="o",
        label=metric.upper(),
    )

plt.axvline(
    x=selected_threshold,
    linestyle="--",
    label="Selected threshold",
)

plt.axhline(
    y=MIN_PRECISION,
    linestyle=":",
    label="Minimum precision",
)

plt.xlabel("Decision Threshold")
plt.ylabel("Score")

plt.title(
    f"Threshold Analysis: {selected_model_name}"
)

plt.ylim(0, 1.05)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ==================================================
# 16. Experiment summary
# ==================================================

print("\nModel optimization completed successfully!")
print("Results are exploratory OOF selection metrics.")
print("Independent evaluation is still required.")
print("Reserved test data was not used.")