# Day 6 — Model Optimization, Decision Threshold Tuning & Independent Evaluation

## 1. Session Overview

| Item | Description |
|---|---|
| Date | December 15, 2026 |
| Learning Phase | Machine Learning Fundamentals |
| Session | Day 6 |
| Project | Hybrid AI Customer Churn |
| Language | Python |
| Framework | Scikit-learn |
| Status | Implementation completed |

This session focused on optimizing a binary classification model through decision threshold tuning, out-of-fold predictions, precision-recall analysis, and independent evaluation.

Rather than introducing more complex algorithms, the experiment explored how model configuration and decision-making strategies could improve minority-class detection while maintaining an explicit precision constraint.

This session concludes the implementation phase of Machine Learning Fundamentals before transitioning into MLOps.

## 2. Learning Objectives

- Understand decision thresholds in binary classification.
- Differentiate class weighting from threshold optimization.
- Generate out-of-fold predictions using stratified cross-validation.
- Evaluate multiple model and threshold configurations.
- Understand precision-recall curves and Average Precision.
- Use F2-score as a recall-oriented optimization metric.
- Apply constraints during model selection.
- Prevent data leakage during preprocessing and evaluation.
- Evaluate a locked model configuration on independent synthetic data.
- Understand the engineering and business trade-offs of classification decisions.

## 3. Previous Experiment Recap

During Day 5, six classification configurations were compared using five-fold stratified cross-validation.

Balanced Logistic Regression achieved the highest validation recall and F1-score among the evaluated configurations.

| Metric | Logistic Regression | Balanced Logistic Regression |
|---|---:|---:|
| Validation Accuracy | 73.50% | 70.87% |
| Validation Precision | 65.49% | 55.15% |
| Validation Recall | 46.64% | 72.61% |
| Validation F1-score | 53.99% | 62.40% |

Class weighting improved recall by 25.97 percentage points while reducing precision and accuracy.

The Day 6 experiment investigated whether additional improvements could be achieved through decision threshold optimization.

The Day 5 results represent mean cross-validation metrics. Day 6 uses pooled out-of-fold predictions, so the two evaluation approaches should not be treated as identical.

## 4. Decision Threshold

A binary classification model can generate probability estimates instead of directly returning class labels.

In Scikit-learn, these estimates can be obtained using the `predict_proba()` method.

For this project:

- Class 0 represents customers who do not churn.
- Class 1 represents customers who churn.

The decision threshold determines how probability estimates are converted into predicted class labels.

The default decision threshold for binary probability-based classification is generally 0.50.

For this experiment, a customer is classified as churn when the estimated probability of class 1 is greater than or equal to the selected threshold.

Lowering the threshold generally increases the number of positive predictions and can improve recall at the expense of precision.

Increasing the threshold makes the model more selective when assigning positive predictions.

Threshold optimization does not modify the learned model parameters. It modifies the decision rule applied to the model output.

## 5. Class Weighting vs Threshold Optimization

Class weighting and threshold optimization operate at different stages of the machine learning workflow.

| Aspect | Class Weighting | Threshold Optimization |
|---|---|---|
| Execution Stage | Model training | Decision-making |
| Modifies Model Parameters | Yes | No |
| Requires Retraining | Yes | No, for an already trained model |
| Changes Probability Estimates | Potentially | No |
| Changes Classification Decisions | Yes | Yes |
| Primary Purpose | Adjust the influence of different classes during training | Adjust the classification operating point |

Class weighting modifies the training objective by assigning different weights to each class.

Threshold optimization changes how the resulting probability estimates are converted into classification decisions.

Both approaches can be combined to achieve a desired balance between precision and recall.

## 6. Dataset and Evaluation Strategy

The original development dataset contains 1,000 synthetic customer records.

| Dataset Property | Value |
|---|---:|
| Total Records | 1,000 |
| Input Features | 3 |
| Target Variables | 1 |
| Non-churn Customers | 668 |
| Churn Customers | 332 |
| Missing Values | 0 |
| Development Dataset Seed | 42 |

### Input Features

| Feature | Description |
|---|---|
| age | Customer age |
| monthly_bill | Monthly customer billing amount |
| tenure_months | Customer subscription duration |
| churn | Binary classification target |

The customer identifier was excluded from model training.

### Development Split

| Dataset Partition | Records | Percentage |
|---|---:|---:|
| Training Partition | 800 | 80% |
| Reserved Partition | 200 | 20% |

The reserved partition was excluded from the Day 6 threshold selection process.

Because this partition had already been evaluated during Day 4, it was not considered a completely untouched final evaluation dataset.

A new independently generated synthetic dataset was therefore used for final evaluation.

## 7. Out-of-Fold Predictions

Out-of-fold predictions are generated by predicting each training record using a model that was not trained on that particular record.

The experiment used five-fold stratified cross-validation.

| Parameter | Value |
|---|---|
| Cross-validation Strategy | StratifiedKFold |
| Number of Folds | 5 |
| Training Records per Fold | 640 |
| Validation Records per Fold | 160 |
| Shuffle | True |
| Random State | 42 |
| Total OOF Predictions per Model | 800 |

Each fold trained a separate model using four partitions and generated predictions for the remaining partition.

After completing all five folds, every record in the training partition had an out-of-fold probability estimate.

The probability estimates were generated using `cross_val_predict()` with the `predict_proba` method.

This approach allowed threshold configurations to be evaluated without directly predicting the same records used to fit each fold-specific model.

However, because the pooled OOF predictions were subsequently used for model and threshold selection, the selected performance metrics remained exploratory rather than fully independent estimates.

## 8. Model Optimization Configuration

Two model candidates were evaluated:

1. Logistic Regression.
2. Logistic Regression with balanced class weights.

Both candidates used a Scikit-learn Pipeline containing StandardScaler and LogisticRegression.

### Experiment Parameters

| Parameter | Value |
|---|---|
| Model Candidates | 2 |
| Minimum Threshold | 0.10 |
| Maximum Threshold | 0.90 |
| Threshold Interval | 0.05 |
| Threshold Candidates | 17 |
| Total Configurations | 34 |
| Optimization Metric | F2-score |
| Minimum Precision | 50% |
| Random State | 42 |

The experiment evaluated 17 decision thresholds for each model candidate, resulting in 34 model-threshold configurations.

Probability estimates were generated once per model through cross-validation and reused across all threshold candidates.

This avoided unnecessary model retraining for every threshold.

The minimum precision requirement of 50% was an educational experiment constraint rather than a validated business requirement.

## 9. Evaluation Metrics

The following metrics were used throughout the experiment.

| Metric | Purpose |
|---|---|
| Accuracy | Measures the overall proportion of correct predictions |
| Precision | Measures the proportion of predicted churn customers who actually churn |
| Recall | Measures the proportion of actual churn customers successfully detected |
| F1-score | Balances precision and recall |
| F2-score | Places greater emphasis on recall |
| Average Precision | Summarizes precision-recall performance across score thresholds |
| Confusion Matrix | Provides detailed classification outcomes |

### F2-score

The F2-score was selected as the primary optimization metric because detecting customers who are likely to churn was prioritized in this experiment.

The general F-beta formula is:

F-beta = (1 + beta²) × Precision × Recall / (beta² × Precision + Recall)

For beta = 2:

F2 = 5 × Precision × Recall / (4 × Precision + Recall)

Unlike F1-score, F2-score gives greater importance to recall.

However, maximizing F2-score without additional constraints could result in excessive positive predictions.

Therefore, a minimum precision constraint was applied during model selection.

## 10. Default Threshold Evaluation

Before optimizing the decision threshold, both model candidates were evaluated at a threshold of 0.50 using pooled OOF predictions.

| Metric | Logistic Regression | Balanced Logistic Regression |
|---|---:|---:|
| Threshold | 0.50 | 0.50 |
| Accuracy | 73.50% | 70.87% |
| Precision | 63.92% | 54.67% |
| Recall | 46.62% | 72.56% |
| F1-score | 53.91% | 62.36% |
| F2-score | 49.28% | 68.10% |
| True Negative | 464 | 374 |
| False Positive | 70 | 160 |
| False Negative | 142 | 73 |
| True Positive | 124 | 193 |

Balanced class weighting significantly improved minority-class detection at the default threshold.

However, the improvement came with an increase in false positive predictions.

## 11. Threshold Optimization Results

All 34 model-threshold configurations were evaluated.

Configurations with precision below 50% were excluded from model selection.

The remaining configurations were ranked according to the following priorities:

1. Highest F2-score.
2. Highest precision in the event of an F2-score tie.
3. Highest recall in the event of a remaining tie.

### Top Five Eligible Configurations

| Model | Threshold | Accuracy | Precision | Recall | F1-score | F2-score |
|---|---:|---:|---:|---:|---:|---:|
| Balanced Logistic Regression | 0.45 | 67.25% | 50.50% | 76.32% | 60.78% | 69.24% |
| Logistic Regression | 0.30 | 68.13% | 51.41% | 75.56% | 61.19% | 69.07% |
| Balanced Logistic Regression | 0.50 | 70.87% | 54.67% | 72.56% | 62.36% | 68.10% |
| Logistic Regression | 0.35 | 71.13% | 55.13% | 70.68% | 61.94% | 66.90% |
| Balanced Logistic Regression | 0.55 | 71.50% | 56.17% | 65.04% | 60.28% | 63.05% |

Balanced Logistic Regression with a threshold of 0.45 achieved the highest eligible F2-score.

The difference between the two highest-ranked configurations was only 0.17 percentage points.

This small difference does not establish statistically significant superiority of the balanced model.

### Constraint-Based Selection

Balanced Logistic Regression at a threshold of 0.30 achieved an F2-score of 75.37%.

However, its precision was only 44.34%, which violated the minimum precision requirement.

This configuration was excluded despite achieving a higher F2-score.

The experiment demonstrated that model selection should consider both optimization objectives and operational constraints rather than maximizing a single metric.

## 12. Selected Model Configuration

The following configuration was selected and locked before independent evaluation.

| Parameter | Selected Value |
|---|---|
| Algorithm | Logistic Regression |
| Class Weight | balanced |
| Preprocessing | StandardScaler |
| Maximum Iterations | 1,000 |
| Decision Threshold | 0.45 |
| Selection Metric | F2-score |
| Minimum Precision | 50% |

### Selected OOF Performance

| Metric | Result |
|---|---:|
| Accuracy | 67.25% |
| Precision | 50.50% |
| Recall | 76.32% |
| F1-score | 60.78% |
| F2-score | 69.24% |
| Average Precision | 64.33% |

The selected configuration met the experimental precision requirement while achieving the highest eligible F2-score among the evaluated candidates.

The threshold was selected from a discrete search grid and should not be interpreted as a globally optimal threshold.

## 13. Confusion Matrix Analysis

### Original Logistic Regression — Threshold 0.50

| Actual / Predicted | Not Churn | Churn |
|---|---:|---:|
| Not Churn | 464 | 70 |
| Churn | 142 | 124 |

### Optimized Balanced Logistic Regression — Threshold 0.45

| Actual / Predicted | Not Churn | Churn |
|---|---:|---:|
| Not Churn | 335 | 199 |
| Churn | 63 | 203 |

### Classification Outcome Comparison

| Outcome | Original Model | Optimized Model | Difference |
|---|---:|---:|---:|
| True Negative | 464 | 335 | -129 |
| False Positive | 70 | 199 | +129 |
| False Negative | 142 | 63 | -79 |
| True Positive | 124 | 203 | +79 |

The optimized configuration reduced false negatives from 142 to 63, representing a relative reduction of approximately 55.63%.

The number of correctly detected churn customers increased by 79 on a net basis.

Recall increased from 46.62% to 76.32%, representing an improvement of 29.70 percentage points.

However, false positives increased from 70 to 199.

This demonstrated the trade-off between improving minority-class detection and maintaining classification precision.

## 14. Precision-Recall Analysis

Precision-recall analysis was used to evaluate classification performance across different decision thresholds.

The precision-recall curve provides a useful perspective when evaluating classification problems where the positive class is less frequent than the negative class.

### Average Precision Comparison

| Model | Average Precision |
|---|---:|
| Positive Class Prevalence — Reference Baseline | 0.3325 |
| Logistic Regression | 0.6426 |
| Balanced Logistic Regression | 0.6433 |

The difference in Average Precision between the two model candidates was approximately 0.0007, equivalent to 0.07 percentage points.

Although class weighting substantially improved recall at the default decision threshold, the Average Precision values remained nearly identical.

This suggests that the two models had similar overall ranking performance in this experiment.

Average Precision summarizes precision-recall performance across score thresholds. It does not establish whether the estimated probabilities are well calibrated.

The optimization script also includes visualization code for:

- Out-of-fold precision-recall curves.
- Positive class prevalence reference line.
- Selected classification operating point.
- Precision, recall, F1-score, and F2-score across decision thresholds.
- Minimum precision constraint.

The numerical results were reviewed. Visual inspection of the generated plots remains pending.

## 15. Data Leakage Prevention

Data leakage occurs when information that should not be available during model training or prediction influences the learning process.

Common examples include:

- Applying preprocessing to the entire dataset before splitting it.
- Including target-derived information in input features.
- Selecting model configurations using final evaluation data.
- Repeatedly tuning a model based on test dataset performance.
- Applying resampling before cross-validation instead of within training folds.

The following practices were applied in this project:

- Excluding customer identifiers from input features.
- Using a Scikit-learn Pipeline for preprocessing and model training.
- Fitting StandardScaler within each cross-validation training fold.
- Generating out-of-fold predictions.
- Excluding the reserved partition from threshold optimization.
- Locking the selected model configuration before independent evaluation.
- Generating a separate synthetic evaluation dataset.
- Avoiding further threshold tuning after independent evaluation.

These practices reduce common sources of evaluation leakage and provide a more reliable experimental workflow.

## 16. Independent Evaluation Methodology

After selecting the model configuration, an independent evaluation experiment was performed.

The selected algorithm, class weights, preprocessing configuration, and decision threshold were kept unchanged.

The final model was trained using all 1,000 records from the original development dataset.

A separate dataset containing 1,000 new synthetic customer records was generated using the same underlying data generation mechanism but a different random seed.

| Parameter | Value |
|---|---|
| Development Dataset | customer_churn_v2.csv |
| Independent Evaluation Dataset | customer_churn_evaluation.csv |
| Training Records | 1,000 |
| Independent Evaluation Records | 1,000 |
| Development Random Seed | 42 |
| Evaluation Random Seed | 2026 |
| Selected Model | Balanced Logistic Regression |
| Decision Threshold | 0.45 |
| Minimum Precision | 50% |

The independent evaluation dataset was not used for model fitting or threshold selection.

The purpose of this experiment was to evaluate generalization to a new synthetic sample generated from the same underlying process.

It does not establish generalization to real-world customer behavior or different data-generating distributions.

## 17. Independent Evaluation Dataset

The independent dataset contained the following class distribution.

| Class | Records | Percentage |
|---|---:|---:|
| Not Churn | 632 | 63.20% |
| Churn | 368 | 36.80% |
| Total | 1,000 | 100.00% |

The positive class prevalence was slightly higher than in the original development dataset.

This difference should be considered when interpreting precision, Average Precision, and other evaluation metrics.

## 18. Independent Evaluation Results

The final model was evaluated using the locked decision threshold of 0.45.

| Metric | Independent Evaluation |
|---|---:|
| Accuracy | 64.80% |
| Precision | 51.50% |
| Recall | 74.73% |
| F1-score | 60.98% |
| F2-score | 68.54% |
| Average Precision | 71.25% |

### Precision Requirement

| Requirement | Result |
|---|---:|
| Minimum Precision | 50.00% |
| Achieved Precision | 51.50% |
| Margin | +1.50 percentage points |
| Status | PASS |

The model successfully met the experimental minimum precision requirement without modifying the selected configuration.

The margin above the requirement was relatively small and should not be interpreted as a guarantee that future datasets will consistently satisfy the same constraint.

### Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Not Churn (0) | 0.80 | 0.59 | 0.68 | 632 |
| Churn (1) | 0.51 | 0.75 | 0.61 | 368 |
| Macro Average | 0.66 | 0.67 | 0.64 | 1,000 |
| Weighted Average | 0.70 | 0.65 | 0.65 | 1,000 |

Classification report values are rounded to two decimal places.

## 19. Independent Confusion Matrix

| Actual / Predicted | Not Churn | Churn |
|---|---:|---:|
| Not Churn | 373 | 259 |
| Churn | 93 | 275 |

### Classification Outcomes

| Outcome | Records |
|---|---:|
| True Negative | 373 |
| False Positive | 259 |
| False Negative | 93 |
| True Positive | 275 |
| Correct Predictions | 648 |
| Incorrect Predictions | 352 |
| Total Predictions | 1,000 |

The model successfully detected 275 out of 368 actual churn customers.

This corresponds to a recall of approximately 74.73%.

A total of 93 actual churn customers were not detected.

Additionally, 259 customers who did not churn were incorrectly classified as churn customers.

These results highlight the operational consequences of prioritizing recall.

## 20. OOF vs Independent Evaluation

| Metric | OOF Evaluation | Independent Evaluation | Difference |
|---|---:|---:|---:|
| Accuracy | 67.25% | 64.80% | -2.45 pp |
| Precision | 50.50% | 51.50% | +1.00 pp |
| Recall | 76.32% | 74.73% | -1.59 pp |
| F1-score | 60.78% | 60.98% | +0.20 pp |
| F2-score | 69.24% | 68.54% | -0.70 pp |
| Average Precision | 64.33% | 71.25% | +6.92 pp |

pp = percentage points.

The independent evaluation produced recall and F2-score values relatively close to the OOF selection results.

Precision increased slightly and remained above the experimental minimum requirement.

Average Precision increased by approximately 6.92 percentage points.

However, the increase should not be attributed exclusively to improved model quality because:

- The independent dataset contained a different class distribution.
- The final model was trained on 1,000 records instead of the 640 records used in each cross-validation training fold.
- The evaluation involved different randomly generated customer records.
- Statistical uncertainty was not quantified.

The results provide encouraging evidence of generalization within the synthetic data-generating process, but additional evaluation would be necessary to establish robustness.

## 21. Model Improvement Summary

The optimization process consisted of three major stages.

| Stage | Model | Threshold | Recall | F2-score |
|---|---|---:|---:|---:|
| Initial OOF Baseline | Logistic Regression | 0.50 | 46.62% | 49.28% |
| Class Weighting | Balanced Logistic Regression | 0.50 | 72.56% | 68.10% |
| Threshold Optimization | Balanced Logistic Regression | 0.45 | 76.32% | 69.24% |
| Independent Evaluation | Balanced Logistic Regression | 0.45 | 74.73% | 68.54% |

The first three stages use pooled OOF predictions from the same development partition.

The independent evaluation uses a separate dataset and is presented as a validation result rather than a directly comparable optimization stage.

### OOF Improvement Highlights

| Improvement | Result |
|---|---:|
| Recall Improvement | +29.70 pp |
| F2-score Improvement | +19.96 pp |
| False Negative Reduction | 55.63% |
| Net Additional Detected Churn Customers | 79 |
| Precision Change | -13.42 pp |
| Accuracy Change | -6.25 pp |

The experiment demonstrated that meaningful improvements in minority-class detection can be achieved without introducing more complex machine learning algorithms.

## 22. Engineering and Business Trade-offs

Model optimization is not exclusively a mathematical problem. It also involves operational and business decisions.

A churn prediction system could be used to identify customers who should receive retention offers.

In the independent evaluation, the model identified 534 customers as potential churn customers.

Of these:

- 275 customers actually churned.
- 259 customers did not churn.

If every predicted churn customer received a retention offer, false positive predictions could generate unnecessary intervention costs.

False negative predictions could represent missed opportunities to retain customers.

A production decision threshold should therefore consider:

- Customer lifetime value.
- Retention campaign costs.
- Cost of false positive predictions.
- Cost of false negative predictions.
- Operational capacity.
- Expected intervention effectiveness.
- Probability calibration.
- Business risk tolerance.

The current experiment uses F2-score and minimum precision as simplified proxies for these considerations.

No actual financial impact or causal retention effectiveness was measured.

## 23. Model Readiness Assessment

| Evaluation Area | Status |
|---|---|
| Dataset Preparation | Completed |
| Model Training | Completed |
| Model Comparison | Completed |
| Cross-validation | Completed |
| Class Weighting | Completed |
| Threshold Optimization | Completed |
| Data Leakage Prevention Practices | Applied |
| Independent Synthetic Evaluation | Completed |
| Minimum Precision Requirement | Passed |
| Model Configuration Selection | Completed |
| Real-world Dataset Validation | Not performed |
| Probability Calibration | Not evaluated |
| Statistical Confidence Intervals | Not calculated |
| Business Impact Validation | Not performed |
| Model Serialization | Planned |
| API Serving | Planned |
| Automated Testing | Planned |
| Experiment Tracking | Planned |
| Production Readiness | Not established |

The model is suitable for continuing the educational project into the MLOps phase.

It should not be considered a production-ready customer churn prediction system.

## 24. Project Files

The following files were introduced during Day 6.

| File | Description |
|---|---|
| src/day6_model_optimization.py | OOF predictions, threshold optimization, model selection, and visualization |
| src/day6_independent_evaluation.py | Final model training and independent synthetic evaluation |
| data/customer_churn_evaluation.csv | Independently generated synthetic evaluation dataset |
| LEARNING_NOTES_DAY_06.md | Day 6 learning documentation |

### Execution Commands

Model optimization:

`python src/day6_model_optimization.py`

Independent evaluation:

`python src/day6_independent_evaluation.py`

Both scripts are intended to be executed from the project root using the existing Python virtual environment.

## 25. Experiment Limitations

The following limitations should be considered when interpreting the results.

### Synthetic Data

Both development and evaluation datasets were generated synthetically.

They do not represent actual customer behavior, operational constraints, or real-world data quality issues.

### Data Generation Assumptions

The target generation mechanism uses a logistic relationship between the input features and churn probability.

This structure may favor Logistic Regression over more complex classification algorithms.

### Limited Feature Set

The model uses only three input features:

- Customer age.
- Monthly billing amount.
- Subscription duration.

A real-world churn prediction system would likely require additional behavioral, transactional, and historical features.

### Limited Threshold Search

The experiment evaluated 17 discrete thresholds per model.

The selected threshold of 0.45 is the best eligible configuration among the evaluated candidates, not necessarily the globally optimal threshold.

### Experimental Selection Bias

The selected OOF performance may be optimistic because the same OOF predictions were used to compare and select model-threshold configurations.

Independent evaluation reduces this concern but does not eliminate all experimental uncertainty.

### Probability Calibration

Probability calibration was not evaluated.

Balanced class weighting can affect probability estimates, and the output should not automatically be interpreted as a reliable estimate of real-world churn risk.

### Baseline Accuracy

The independent evaluation majority-class baseline was 63.20%.

The final model achieved 64.80% accuracy, only 1.60 percentage points above that baseline.

This limited accuracy improvement was accepted within the experiment because recall-oriented performance was the primary objective.

### Statistical Uncertainty

Confidence intervals, repeated independent evaluations, and statistical significance tests were not performed.

The observed differences between model configurations should therefore be interpreted cautiously.

### Evaluation Distribution

The independent evaluation dataset was generated using the same underlying process as the development dataset.

Generalization under distribution shift, data drift, or real-world operational conditions was not tested.

### Business Constraints

The minimum precision requirement was selected for educational purposes.

Actual intervention costs and business requirements were not available.

## 26. Key Learning Outcomes

The main lessons from this session were:

1. A classification model's default decision threshold is not necessarily the most appropriate operating point.

2. Class weighting and threshold optimization solve related problems at different stages of the machine learning workflow.

3. Out-of-fold predictions provide a practical foundation for model and threshold selection.

4. Accuracy alone is insufficient when evaluating classification problems involving class imbalance.

5. F2-score can be useful when recall is more important than precision.

6. Model selection should consider both optimization objectives and explicit constraints.

7. Similar Average Precision values can coexist with substantially different classification outcomes at a fixed threshold.

8. Improving recall can introduce additional false positive predictions and operational costs.

9. Preprocessing pipelines help prevent common forms of data leakage.

10. Independent evaluation is necessary after model configuration selection.

11. More complex algorithms do not automatically produce better results.

12. Machine learning decisions should be supported by experimental evidence, documented assumptions, and clearly stated limitations.

## 27. Machine Learning Fundamentals Summary

Day 6 concludes the implementation phase of Machine Learning Fundamentals.

| Session | Topic | Implementation Status |
|---|---|---|
| Day 1 | Python, NumPy, and Pandas Fundamentals | Completed |
| Day 2 | Data Cleaning and Preprocessing | Completed |
| Day 3 | Exploratory Data Analysis | Completed |
| Day 4 | Logistic Regression and Model Evaluation | Completed |
| Day 5 | Model Comparison, Cross-validation, and Class Weighting | Completed |
| Day 6 | Threshold Optimization and Independent Evaluation | Completed |

### Project Milestones

| Milestone | Result |
|---|---:|
| Learning Sessions | 6 |
| Development Records | 1,000 |
| Independent Evaluation Records | 1,000 |
| Model Configurations Compared in Day 5 | 6 |
| Model-threshold Configurations Evaluated in Day 6 | 34 |
| Cross-validation Folds | 5 |
| Selected Decision Threshold | 0.45 |
| OOF Recall Improvement | +29.70 pp |
| Independent Evaluation Recall | 74.73% |
| Independent Evaluation Precision | 51.50% |

The project progressed from basic numerical operations and data preparation to structured model experimentation, optimization, and independent evaluation.

The implementation milestone is complete, while documentation, portfolio publication, and the final learning assessment remain part of the phase completion process.

## 28. Next Session — MLOps Fundamentals

The next implementation session will focus on transitioning the trained machine learning model into a reusable software component.

### Day 7 — Model Serialization and API Serving

Planned learning objectives:

- Understand model serialization.
- Persist a trained Scikit-learn Pipeline using Joblib.
- Preserve feature definitions and the selected decision threshold.
- Load model artifacts without retraining.
- Understand model artifact compatibility and security considerations.
- Implement a prediction API using FastAPI.
- Validate prediction request schemas.
- Return probability estimates and classification decisions.
- Separate model training from model inference.
- Establish the foundation for reproducible model serving.

The selected model configuration will be carried forward into the MLOps phase.

The serialized model must preserve the decision threshold of 0.45 as part of its inference configuration. Saving the trained estimator alone would not automatically preserve the custom decision rule.

## 29. Official Documentation

The following official documentation provides references for the concepts and implementation used in this session.

### Scikit-learn

- [Tuning the Decision Threshold](https://scikit-learn.org/stable/modules/classification_threshold.html)
- [Cross-validation: Evaluating Estimator Performance](https://scikit-learn.org/stable/modules/cross_validation.html)
- [StratifiedKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html)
- [cross_val_predict](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_predict.html)
- [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html)
- [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [F-beta Score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.fbeta_score.html)
- [Precision-Recall Curve](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html)
- [Average Precision Score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)
- [Confusion Matrix](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html)
- [Common Pitfalls and Recommended Practices](https://scikit-learn.org/stable/common_pitfalls.html)
- [Probability Calibration](https://scikit-learn.org/stable/modules/calibration.html)

### NumPy

- [Random Generator](https://numpy.org/doc/stable/reference/random/generator.html)
- [numpy.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html)

### Matplotlib

- [Matplotlib Documentation](https://matplotlib.org/stable/)

## 30. Conclusion

Day 6 demonstrated how a machine learning model can be improved through systematic experimentation rather than relying exclusively on algorithm complexity.

By combining balanced class weighting, out-of-fold predictions, decision threshold optimization, and constraint-based model selection, the experiment improved OOF recall from 46.62% to 76.32%.

The selected configuration subsequently achieved 74.73% recall and 51.50% precision on an independent synthetic evaluation dataset, satisfying the experimental minimum precision requirement.

The results also highlighted the trade-offs associated with improving minority-class detection, particularly the increase in false positive predictions.

The most important outcome of this session was not simply achieving a higher evaluation score, but understanding how to design, evaluate, select, and document a machine learning model using a structured engineering approach.

This establishes the foundation for the next learning phase: MLOps, model lifecycle management, and reliable model serving.

---

**Learning Phase:** Machine Learning Fundamentals

**Implementation Status:** Completed

**Final Assessment:** Pending

**Next Phase:** MLOps Fundamentals

**Career Roadmap:** DevOps → MLOps → Hybrid AI Engineering