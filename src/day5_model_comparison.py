from pathlib import Path

import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score,
)

# 1. Load dataset
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "customer_churn_v2.csv"

df = pd.read_csv(DATA_PATH)

# 2. Separate features and target
X = df[["age", "monthly_bill", "tenure_months"]]
y = df["churn"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("Total dataset:", len(df))
print("Training data:", len(X_train))
print("Testing data:", len(X_test))

# 4. Define candidate models
models = {
    "Majority Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000))
    ]),

    "Logistic Regression (Balanced)": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Decision Tree (Limited)": DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=10,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),
}

# 5. configure cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 6. Define evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(
        precision_score,
        zero_division=0
    ),
    "recall": make_scorer(
        recall_score,
        zero_division=0
    ),
    "f1": make_scorer(
        f1_score,
        zero_division=0
    ),
}

# 7. Evaluate candidate models
results = []

for name, model in models.items():

    print(f"\nEvaluating {name}...")

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
    )

    train_accuracy = scores["train_accuracy"].mean()
    val_accuracy = scores["test_accuracy"].mean()

    results.append({
        "model": name,
        "train_accuracy": train_accuracy,
        "val_accuracy": val_accuracy,
        "val_precision": scores["test_precision"].mean(),
        "val_recall": scores["test_recall"].mean(),
        "val_f1": scores["test_f1"].mean(),
        "recall_std": scores["test_recall"].std(),
        "accuracy_gap": train_accuracy - val_accuracy,
    })

# 8. Display comparison
result_df = pd.DataFrame(results)

result_df = result_df.sort_values(
    by="val_recall",
    ascending=False
)

print("\nModel Comparison Results:")
print(
    result_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nEvaluation completed successfully!")