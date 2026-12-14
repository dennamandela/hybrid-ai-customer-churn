# Day 5 — Model Comparison and Improvement

**Date:** December 14, 2026  
**Phase:** Machine Learning Fundamentals  
**Status:** Completed — Learning and Implementation

## 1. Learning Objectives

- Understand Decision Tree and Random Forest classifiers.
- Establish a majority-class baseline.
- Implement stratified cross-validation.
- Compare multiple classification models.
- Identify potential overfitting.
- Improve minority-class detection using class weighting.
- Select a model based on evaluation metrics and business objectives.

## 2. Dataset

The experiment reused the synthetic customer churn dataset generated on Day 4.

| Property | Value |
|---|---:|
| Dataset | customer_churn_v2.csv |
| Total records | 1,000 |
| Training records | 800 |
| Testing records | 200 |
| Features | 3 |
| Not churn | 668 |
| Churn | 332 |
| Missing values | 0 |

Input features:

- `age`
- `monthly_bill`
- `tenure_months`

Target variable:

- `churn`: binary classification target (0 or 1).

The dataset contains moderate class imbalance, with approximately twice as many non-churn customers as churn customers.

## 3. Candidate Models

Six model configurations were evaluated.

| Model | Configuration |
|---|---|
| Majority Baseline | DummyClassifier, most_frequent |
| Logistic Regression | StandardScaler, max_iter=1000 |
| Logistic Regression Balanced | StandardScaler, max_iter=1000, class_weight=balanced |
| Decision Tree | Default complexity, random_state=42 |
| Decision Tree Limited | max_depth=5, min_samples_leaf=10 |
| Random Forest | n_estimators=100, random_state=42 |

### Majority Baseline

The baseline always predicts the most frequent class in the training data. It establishes a minimum reference point for evaluating more complex models.

### Decision Tree

A Decision Tree learns hierarchical decision rules by partitioning the feature space.

An unrestricted tree can fit training data excessively, resulting in poor generalization.

### Random Forest

Random Forest combines multiple Decision Trees trained with variations in samples and features.

The classifier aggregates predicted class probabilities across trees. This approach can reduce variance compared with an individual Decision Tree.

### Logistic Regression

Logistic Regression estimates class probabilities using a logistic function applied to a linear combination of input features.

Feature scaling was included through a Scikit-learn Pipeline.

## 4. Evaluation Methodology

The dataset was divided using a stratified 80/20 train-test split with random_state=42.

Model comparison was performed exclusively on the 800 training records using five-fold stratified cross-validation.

Each cross-validation iteration used:

- 640 training records.
- 160 validation records.

The remaining 200 test records were excluded from Day 5 model selection.

```mermaid
flowchart TD
    A[Dataset: 1000 records] --> B[Training set: 800 records]
    A --> C[Test set: 200 records]
    B --> D[5-Fold Stratified Cross-Validation]
    D --> E[Train candidate models]
    E --> F[Evaluate validation metrics]
    F --> G[Compare model performance]
    G --> H[Select candidate model]
    C --> I[Reserved from Day 5 model selection]
```

The Logistic Regression preprocessing pipeline ensures that StandardScaler is fitted independently within each training fold.

The test set was previously evaluated on Day 4 and should not be considered a completely untouched final holdout.

## 5. Evaluation Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall correct predictions |
| Precision | Measures correctness of positive predictions |
| Recall | Measures detection of actual churn customers |
| F1-score | Balances precision and recall |
| Recall standard deviation | Measures recall variation across folds |
| Accuracy gap | Compares training and validation accuracy |

The primary experimental objective was to improve churn recall while maintaining a reasonable balance between precision and recall.

## 6. Initial Experiment Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 73.50% | 65.49% | 46.64% | 53.99% |
| Decision Tree | 65.62% | 48.55% | 50.40% | 49.32% |
| Decision Tree Limited | 69.00% | 55.13% | 39.84% | 45.70% |
| Random Forest | 71.75% | 60.72% | 45.14% | 51.37% |
| Majority Baseline | 66.75% | 0.00% | 0.00% | 0.00% |

All values represent mean validation scores from five-fold cross-validation.

The initial Logistic Regression model achieved the highest accuracy, precision, and F1-score.

However, its recall remained relatively low, indicating that many actual churn customers were not detected.

## 7. Overfitting Analysis

| Model | Training Accuracy | Validation Accuracy | Accuracy Gap |
|---|---:|---:|---:|
| Decision Tree | 100.00% | 65.62% | 34.38 pp |
| Random Forest | 100.00% | 71.75% | 28.25 pp |
| Decision Tree Limited | 77.81% | 69.00% | 8.81 pp |
| Logistic Regression | 74.53% | 73.50% | 1.03 pp |
| Majority Baseline | 66.75% | 66.75% | 0.00 pp |

The unrestricted Decision Tree demonstrated strong indications of overfitting.

Limiting tree depth and increasing the minimum number of samples per leaf reduced the accuracy gap from 34.38 to 8.81 percentage points.

However, the constrained model also produced lower recall and F1-score.

Random Forest improved validation accuracy compared with the unrestricted Decision Tree, but retained a substantial training-validation accuracy gap.

Logistic Regression demonstrated a smaller accuracy gap and stronger overall validation performance.

## 8. Class Weight Experiment

To improve minority-class detection, a balanced Logistic Regression configuration was introduced.

```python
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])
```

Class weighting adjusts the contribution of each class to the training objective based on class frequency.

The balanced class weight is calculated as:

```text
class_weight = n_samples / (n_classes * class_count)
```

Unlike oversampling or undersampling, class weighting does not modify the number of training records.

The weights are calculated using the training data within each cross-validation fold.

## 9. Final Experiment Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression Balanced | 70.87% | 55.15% | 72.61% | 62.40% |
| Logistic Regression | 73.50% | 65.49% | 46.64% | 53.99% |
| Decision Tree | 65.62% | 48.55% | 50.40% | 49.32% |
| Random Forest | 71.75% | 60.72% | 45.14% | 51.37% |
| Decision Tree Limited | 69.00% | 55.13% | 39.84% | 45.70% |
| Majority Baseline | 66.75% | 0.00% | 0.00% | 0.00% |

### Class Weight Impact

| Metric | Original | Balanced | Change |
|---|---:|---:|---:|
| Accuracy | 73.50% | 70.87% | -2.63 pp |
| Precision | 65.49% | 55.15% | -10.34 pp |
| Recall | 46.64% | 72.61% | +25.97 pp |
| F1-score | 53.99% | 62.40% | +8.41 pp |
| Recall standard deviation | 5.15 pp | 7.97 pp | +2.82 pp |
| Accuracy gap | 1.03 pp | -0.37 pp | -1.40 pp |

Class weighting improved mean validation recall by approximately 55.68% relative to the original Logistic Regression configuration.

The improvement came with reduced precision and accuracy, demonstrating an important classification trade-off.

Recall also became more variable across validation folds.

## 10. Handling Undefined Metrics

The majority-class baseline does not predict positive samples, making positive-class precision undefined.

Scikit-learn initially generated UndefinedMetricWarning messages during evaluation.

The scoring configuration was updated to explicitly handle undefined metrics.

```python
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
```

Undefined precision is represented as zero for reporting consistency.

This does not change the predictions or improve model performance.

## 11. Model Selection

**Selected candidate: Logistic Regression with balanced class weights.**

Selection rationale:

- Highest mean validation recall: 72.61%.
- Highest mean validation F1-score: 62.40%.
- Small training-validation accuracy gap.
- Relatively simple and interpretable model architecture.
- Alignment with the assumed churn detection objective.

The selected configuration is a candidate for further optimization, not a production-ready model.

## 12. Key Engineering Lessons

- Model complexity does not guarantee better performance.
- Accuracy alone is insufficient for evaluating imbalanced classification problems.
- A simple baseline is essential for meaningful model comparison.
- Cross-validation provides performance estimates across multiple data partitions.
- Restricting model complexity can reduce indications of overfitting.
- Class weighting can improve minority-class detection without changing dataset size.
- Improving recall may reduce precision.
- Model selection should reflect the intended business objective.
- Preprocessing must be fitted within training folds to prevent data leakage.
- Evaluation data should remain separate from model selection.

## 13. Limitations

- The dataset is synthetic and does not represent verified customer behavior.
- The synthetic generation process favors a logistic relationship between features and churn probability.
- Only a limited number of model configurations were evaluated.
- Hyperparameter search has not been performed.
- Decision threshold optimization has not been performed.
- Probability calibration has not been evaluated.
- The business costs of false positives and false negatives have not been established.
- Cross-validation results were used for model selection and require independent confirmation.
- The Day 4 test set has already been inspected.
- No production deployment or real-world performance validation has been performed.

## 14. Implementation

New source file:

```text
src/day5_model_comparison.py
```

Execution:

```powershell
python src/day5_model_comparison.py
```

The script evaluates six candidate configurations and reports mean validation metrics, training accuracy, recall variability, and accuracy gaps.

## 15. Official Documentation

- Decision Trees: https://scikit-learn.org/stable/modules/tree.html
- Ensemble Methods: https://scikit-learn.org/stable/modules/ensemble.html
- Cross-Validation: https://scikit-learn.org/stable/modules/cross_validation.html
- Logistic Regression: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
- Class Weight: https://scikit-learn.org/stable/modules/generated/sklearn.utils.class_weight.compute_class_weight.html
- Model Evaluation: https://scikit-learn.org/stable/modules/model_evaluation.html
- Common Pitfalls: https://scikit-learn.org/stable/common_pitfalls.html
- Classification Threshold: https://scikit-learn.org/stable/modules/classification_threshold.html
- Probability Calibration: https://scikit-learn.org/stable/modules/calibration.html

## 16. Next Session

Day 6 — Model Optimization, Decision Threshold Tuning and Data Leakage Prevention.

Planned activities:

- Optimize the selected Logistic Regression configuration.
- Explore decision threshold tuning.
- Analyze precision-recall trade-offs.
- Evaluate confusion matrices using out-of-fold predictions.
- Review data leakage prevention.
- Prepare the selected model for serialization and API serving.