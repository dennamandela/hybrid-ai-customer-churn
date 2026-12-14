from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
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
    stratify=y
)

print("Total dataset:", len(df))
print("Training data:", len(X_train))
print("Testing data:", len(X_test))

# 4. Create ML pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# 5. Train model
model.fit(X_train, y_train)

print("\nModel trained successfully!")

# 6. Predict testing data
y_pred = model.predict(X_test)

# 7. Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel accuracy: {accuracy:.2%}")

print("\nMajority-class baseline:")
baseline = (y_test == y_train.mode().iloc[0]).mean()
print(f"{baseline:.2%}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 8. Predict new customers
new_customers = pd.DataFrame({
    "age": [25, 45],
    "monthly_bill": [450000, 100000],
    "tenure_months": [3, 48]
})

predictions = model.predict(new_customers)
probabilities = model.predict_proba(new_customers)

new_customers["predicted_churn"] = predictions
new_customers["churn_probability"] = probabilities[:, 1]

print("\nNew Customer Predictions:")
print(new_customers.to_string(index=False))