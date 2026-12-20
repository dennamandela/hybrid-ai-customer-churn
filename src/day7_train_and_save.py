import json 
import platform 
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# 1. Project configuration
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "customer_churn_v2.csv"
MODEL_DIR = ROOT_DIR / "models"

MODEL_PATH = MODEL_DIR / "churn_model.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

FEATURES = [
    "age",
    "monthly_bill",
    "tenure_months",
]

TARGET = "churn"
THRESHOLD = 0.45
MODEL_VERSION = "1.0.0"

def main ():
    # 2. Create model directory
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 3. Load training dataset
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    y = df[TARGET]

    print(f"Training records: {len(df)}")
    print(f"Input features: {FEATURES}")

    # 4. Build model pipeline
    model = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            ),
        ),
    ])

    # 5. Train model
    model.fit(X, y)

    print("Model trained successfully!")

    # 6. Serialize fitted pipeline
    joblib.dump(model, MODEL_PATH)

    print(f"Model artifact: {MODEL_PATH.name}")

    # 7. Build model metadata
    metadata = {
        "model_name": "customer-churn-classifier",
        "model_version": MODEL_VERSION,
        "algorithm": "LogisticRegression",
        "preprocessing": "StandardScaler",
        "class_weight": "balanced",
        "decision_threshold": THRESHOLD,
        "features": FEATURES,
        "target": TARGET,
        "positive_class": 1,
        "training_records": len(df),
        "training_dataset": DATA_PATH.name,
        "trained_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "library_versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }

    # 8. Save metadata
    with METADATA_PATH.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)
    
    print(f"Model metadata: {METADATA_PATH.name}")
    print(f"Model version: {MODEL_VERSION}")
    print(f"Decision threshold: {THRESHOLD}")

    print("\nModel serialization completed successfully!")

if __name__ == "__main__":
    main()