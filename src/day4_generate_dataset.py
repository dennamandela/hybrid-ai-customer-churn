from pathlib import Path

import numpy as np
import pandas as pd

# Project configuration
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

DATA_DIR.mkdir(exist_ok=True)

# Random generator
rng = np.random.default_rng(42)

n_customers = 1000

# Generate customer features
age = rng.integers(18, 66, size=n_customers)

monthly_bill = rng.integers(
    50000, 500001, size=n_customers
)

tenure_months = rng.integers(
    1, 61, size=n_customers
)

# Simulate churn probability
logits = (
    -1.0
    + 0.000008 * (monthly_bill - 250000)
    - 0.04 * (tenure_months - 24)
    + 0.01 * (age - 40)
)

probability = 1 / (1 + np.exp(-logits))

# Generate target labels
churn = rng.binomial(1, probability)

# Create DataFrame
df = pd.DataFrame({
    "customer": [
        f"C{i:04d}" for i in range(1, n_customers + 1)
    ],
    "age": age,
    "monthly_bill": monthly_bill,
    "tenure_months": tenure_months,
    "churn": churn
})

# Export dataset
output_path = DATA_DIR / "customer_churn_v2.csv"

df.to_csv(output_path, index=False)

# Inspect dataset
print("Dataset generated successfully!")
print("Dataset shape:", df.shape)

print("\nFirst 5 customers:")
print(df.head())

print("\nChurn distribution:")
print(df["churn"].value_counts())

print("\nChurn percentage:")
print(df["churn"].value_counts(normalize=True) * 100)

print("\nMissing values:")
print(df.isnull().sum())