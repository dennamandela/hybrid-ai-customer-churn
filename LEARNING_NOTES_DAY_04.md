# Day 4 — Machine Learning Fundamentals

## 1. Learning Objectives

- Understand the supervised machine learning workflow.
- Generate a reproducible synthetic dataset.
- Perform stratified train/test splitting.
- Understand feature scaling and preprocessing pipelines.
- Train a Logistic Regression classification model.
- Evaluate model performance using classification metrics.
- Understand decision thresholds and their impact on predictions.

## 2. Dataset Generation

The original five-record dataset was preserved for previous learning sessions. A new synthetic dataset containing 1,000 customer records was generated using NumPy.

**Dataset:** `data/customer_churn_v2.csv`

| Column | Data Type | Purpose |
|---|---|---|
| customer | String | Customer identifier |
| age | Integer | Input feature |
| monthly_bill | Integer | Input feature |
| tenure_months | Integer | Input feature |
| churn | Integer | Binary target |

### Dataset Summary

| Metric | Value |
|---|---:|
| Total records | 1,000 |
| Input features | 3 |
| Missing values | 0 |
| Not churn | 668 (66.8%) |
| Churn | 332 (33.2%) |

The dataset was generated using a fixed random seed of 42 to support reproducibility.

Churn labels were generated probabilistically using a sigmoid function and predefined synthetic relationships between customer characteristics and churn probability.

## 3. Machine Learning Workflow

The following workflow was implemented:

```text
Synthetic Dataset
        |
Feature and Target Separation
        |
Stratified Train/Test Split
        |
StandardScaler
        |
Logistic Regression
        |
Model Prediction
        |
Model Evaluation
```

## 4. Train/Test Split

The dataset was divided into training and testing subsets using `train_test_split()`.

| Configuration | Value |
|---|---|
| Training ratio | 80% |
| Testing ratio | 20% |
| Training records | 800 |
| Testing records | 200 |
| Random state | 42 |
| Stratification | Enabled |

Stratification was applied to preserve approximately the original target class distribution across both subsets.

## 5. Feature Scaling and ML Pipeline

The preprocessing and classification stages were combined using Scikit-learn's `Pipeline`.

```python
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])
```

StandardScaler was used because the input features have significantly different numerical scales.

The pipeline ensures that preprocessing statistics are learned from the training data and consistently applied during inference.

This approach reduces the risk of preprocessing-related data leakage.

## 6. Model Training

Logistic Regression was selected as the initial classification model because of its simplicity and suitability as a baseline for binary classification.

```python
model.fit(X_train, y_train)
```

The model was successfully trained using 800 customer records.

Predictions were generated using the remaining 200 test records.

```python
y_pred = model.predict(X_test)
```

## 7. Model Evaluation

### Overall Performance

| Metric | Result |
|---|---:|
| Model accuracy | 71.00% |
| Majority-class baseline | 67.00% |
| Absolute improvement | 4 percentage points |
| Correct predictions | 142 |
| Incorrect predictions | 58 |

The trained model outperformed the majority-class baseline on the current test dataset. However, the improvement was limited and requires further validation.

### Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Not churn (0) | 0.76 | 0.83 | 0.79 | 134 |
| Churn (1) | 0.57 | 0.47 | 0.52 | 66 |
| Macro average | 0.67 | 0.65 | 0.65 | 200 |
| Weighted average | 0.70 | 0.71 | 0.70 | 200 |

### Confusion Matrix

```text
                  Predicted
                  0       1

Actual    0      111      23
          1       35      31
```

| Component | Count |
|---|---:|
| True Negative | 111 |
| False Positive | 23 |
| False Negative | 35 |
| True Positive | 31 |

The primary limitation is the relatively low recall for the churn class.

The model successfully identified 31 out of 66 actual churn cases while missing the remaining 35 cases.

This demonstrates why accuracy alone is insufficient for evaluating classification models, particularly when the target classes are imbalanced.

## 8. New Customer Predictions

Two hypothetical customer profiles were evaluated.

| Feature | Customer A | Customer B |
|---|---:|---:|
| Age | 25 | 45 |
| Monthly bill | 450,000 | 100,000 |
| Tenure (months) | 3 | 48 |
| Predicted churn | 1 | 0 |
| Estimated churn probability | 80.66% | 5.11% |

The predictions are consistent with the relationships defined during synthetic dataset generation.

These probabilities are model estimates and should not be interpreted as guaranteed customer outcomes.

## 9. Decision Threshold

The default binary classification probability threshold is 0.5.

Reducing the decision threshold can increase the number of customers classified as churn, potentially improving recall at the expense of precision.

Threshold optimization should be performed using validation data or cross-validation rather than the final test dataset.

Threshold tuning was studied conceptually during this session but has not yet been implemented or evaluated in the training script.

## 10. Engineering Lessons

- Successful model training does not guarantee acceptable model performance.
- Accuracy should not be used as the sole evaluation metric.
- Evaluation metrics should reflect business objectives.
- Recall is particularly relevant when missing positive cases is costly.
- Confusion matrices help identify different types of classification errors.
- Preprocessing pipelines improve consistency between training and inference.
- Reproducibility is an important foundation for MLOps.
- Changing algorithms is not the only approach to improving model performance.

## 11. Current Limitations

- The dataset is entirely synthetic.
- The target-generation process uses predefined relationships rather than real customer behavior.
- Only one machine learning algorithm has been evaluated.
- Evaluation is based on a single train/test split.
- Cross-validation has not been implemented.
- Class weighting and threshold optimization have not been evaluated.
- The trained model has not been serialized or deployed.
- Production readiness has not been established.

## 12. Implementation Files

```text
data/
└── customer_churn_v2.csv

src/
├── day4_generate_dataset.py
└── day4_train_model.py
```

## 13. Official Documentation

- NumPy Random Generator: https://numpy.org/doc/stable/reference/random/generator.html
- Scikit-learn Train/Test Split: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
- Scikit-learn StandardScaler: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
- Scikit-learn Pipeline: https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html
- Scikit-learn Logistic Regression: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
- Scikit-learn Model Evaluation: https://scikit-learn.org/stable/modules/model_evaluation.html
- Scikit-learn Decision Threshold: https://scikit-learn.org/stable/modules/classification_threshold.html
- Scikit-learn Common Pitfalls: https://scikit-learn.org/stable/common_pitfalls.html

## 14. Next Learning Session

Day 5 — Decision Tree, Random Forest, and Model Comparison.

Planned activities:

- Train Decision Tree and Random Forest classifiers.
- Compare classification performance against Logistic Regression.
- Introduce cross-validation.
- Understand model complexity and overfitting.
- Evaluate model selection based on business-oriented metrics.

---

**Learning status:** Day 4 implementation completed.

**Project:** Hybrid AI Customer Churn

**Learning track:** Hybrid AI Engineering