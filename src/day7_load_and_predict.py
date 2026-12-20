import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn

# 1. Project configuration
ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "churn_model.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

def main():
    # 2. Load model metadata
    with METADATA_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        metadata = json.load(file)
    
    features = metadata["features"]
    threshold = metadata["decision_threshold"]
    positive_class = metadata["positive_class"]

    # 3. Check library compatibility
    trained_version = metadata[
        "library_versions"
    ]["scikit_learn"]

    if sklearn.__version__ != trained_version:
        raise RuntimeError(
            "Scikit-learn version mismatch"
        )
    
    # 4. Load trusted model artifact
    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully!")
    print(f"Model name: {metadata['model_name']}")
    print(f"Model version: {metadata['model_version']}")
    print(f"Decision threshold: {threshold}")

    # 5. Prepare new customer data
    customers = pd.DataFrame([
        {
            "age": 25,
            "monthly_bill": 450000,
            "tenure_months": 3,
        },
        {
            "age": 45,
            "monthly_bill": 100000,
            "tenure_months": 48,
        },
        {
            "age": 30,
            "monthly_bill": 250000,
            "tenure_months": 24,
        },
    ])

    # 6. Preserve training feature order
    X = customers[features]

    # 7. Find positive class probability column
    positive_index = list(model.classes_).index(
        positive_class
    )

    # 8. Generate probabilities
    probabilities = model.predict_proba(X)[
        :, positive_index
    ]

    # 9. Apply custom decision threshold
    predictions = (
        probabilities >= threshold
    ).astype(int)

    # 10. Build inference results
    results = customers.copy()

    results["churn_probability"] = probabilities
    results["predicted_churn"] = predictions

    results["prediction_label"] = results[
        "predicted_churn"
    ].map({
        0: "Not Churn",
        1: "Churn",
    })

    print("\nInference Results:")
    print(results.to_string(index=False))

    print("\nInference completed successfully!")
    print("No model retraining performed.")


if __name__ == "__main__":
    main()