# Hybrid AI Customer Churn

A hands-on engineering project focused on building a customer churn prediction system while exploring the foundations of Machine Learning, MLOps, and AI Engineering.

This repository documents my learning journey toward becoming a **Hybrid AI Engineer**, starting with Python programming, data processing, and exploratory data analysis (EDA), then progressing toward model development, evaluation, deployment, and production-oriented AI workflows.

The project follows a documentation-driven, project-based learning approach, combining practical implementation with experimentation and engineering best practices.

## Project Highlights

**Machine Learning Fundamentals implementation completed (Day 1–6).**

| Metric | Current Result |
|---|---:|
| Synthetic development records | 1,000 |
| Independent synthetic evaluation records | 1,000 |
| Day 5 model configurations | 6 |
| Day 6 model-threshold configurations | 34 |
| Cross-validation strategy | 5-fold stratified |
| OOF recall improvement | +29.70 pp |
| Independent evaluation recall | 74.73% |
| Independent evaluation precision | 51.50% |
| Independent evaluation F2-score | 68.54% |
| Completed implementation sessions | 6 |

**Selected model:** Balanced Logistic Regression with a decision threshold of 0.45.

The locked configuration passed the experimental minimum precision requirement of 50% on independent synthetic data. These results do not establish production readiness.

## Project Objectives

- Build a strong foundation in Python for AI and Machine Learning.
- Understand data cleaning and preprocessing techniques.
- Perform Exploratory Data Analysis (EDA).
- Understand customer churn behavior and class imbalance.
- Develop and evaluate Machine Learning classification models.
- Compare algorithms using reproducible evaluation methodologies.
- Identify overfitting and improve model generalization.
- Improve minority-class detection through class weighting and decision threshold optimization.
- Build reproducible preprocessing and training pipelines.
- Explore model deployment, automation, and MLOps practices.
- Establish a foundation for future Generative AI, AI Agents, and Harness Engineering projects.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical computing and synthetic dataset generation |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data visualization |
| Scikit-learn | Preprocessing, classification, cross-validation, and evaluation |
| Joblib | Planned model serialization |
| FastAPI | Planned model serving |
| MLflow | Planned experiment tracking and model management |
| Git | Source control and experiment documentation |

## Machine Learning Architecture

### Model Development and Selection

```mermaid
flowchart TD
    A[Development dataset: 1000 records] --> B[Stratified split]
    B --> C[800 training records]
    B --> D[200 reserved records]
    D --> E[Day 4 holdout evaluation]
    C --> F[Day 5: five-fold CV, six configurations]
    F --> G[Model comparison and overfitting analysis]
    C --> H[Day 6: OOF probabilities for two LR candidates]
    G --> H
    H --> I[Evaluate 34 model-threshold combinations]
    I --> J[Maximize F2 with precision at least 50 percent]
    J --> K[Lock balanced LR and threshold 0.45]
    K --> L[Refit on all 1000 development records]
    A --> L
    L --> M[Independent evaluation]
    N[New synthetic dataset: 1000 records, seed 2026] --> M
    M --> O[Report metrics without further tuning]
```

The 200-record partition was excluded from Day 5 and Day 6 selection, but had already been inspected in Day 4. A separate synthetic sample was therefore generated for independent evaluation after locking the configuration.

### Training and Inference Pipeline

```mermaid
flowchart TD
    A[Development features and labels] --> B[Fit pipeline]
    B --> C[Fitted StandardScaler and balanced Logistic Regression]
    D[New customer features] --> E[Transform using fitted scaler]
    C --> E
    E --> F[Logistic Regression predict_proba]
    F --> G[Estimated churn probability]
    G --> H{Score at least 0.45?}
    H -->|Yes| I[Churn: 1]
    H -->|No| J[Not churn: 0]
```

The fitted pipeline ensures consistent preprocessing. The custom threshold is applied explicitly to positive-class probability estimates. Model persistence and API serving are planned for Day 7; the estimator alone does not preserve this external decision rule.

## Project Structure

```text
hybrid-ai-customer-churn/
├── data/
│   ├── customer_churn.csv
│   ├── customer_churn_v2.csv
│   └── customer_churn_evaluation.csv
├── notebooks/
├── src/
│   ├── day01_numpy.py
│   ├── day01_pandas.py
│   ├── day2_missing_values.py
│   ├── day3_eda.py
│   ├── day4_generate_dataset.py
│   ├── day4_train_model.py
│   ├── day5_model_comparison.py
│   ├── day6_model_optimization.py
│   └── day6_independent_evaluation.py
├── .gitignore
├── LEARNING_NOTES_DAY_01-03.md
├── LEARNING_NOTES_DAY_04.md
├── LEARNING_NOTES_DAY_05.md
├── LEARNING_NOTES_DAY_06.md
├── README.md
└── requirements.txt
```

## Learning Progress

| Day | Topic | Status |
|---|---|---|
| Day 1 | Python, NumPy and Pandas Fundamentals | Completed |
| Day 2 | Data Cleaning and Preprocessing | Completed |
| Day 3 | Exploratory Data Analysis | Completed |
| Day 4 | Machine Learning Fundamentals and Logistic Regression | Completed |
| Day 5 | Model Comparison, Cross-Validation and Class Weighting | Completed |
| Day 6 | Threshold Optimization and Independent Evaluation | Completed |
| Day 7 | Model Serialization and FastAPI Serving | Planned |
| Day 8 | Testing, Refactoring and Documentation | Planned |
| Day 9 | Introduction to MLflow and Experiment Tracking | Planned |

### Day 1 — Python, NumPy & Pandas Fundamentals

**Status:** Completed

**Topics covered:**

- Python lists and NumPy arrays.
- NumPy array creation and operations.
- Pandas DataFrame fundamentals.
- Data selection and Boolean filtering.
- Basic statistical operations.

**Scripts:**

- `src/day01_numpy.py`
- `src/day01_pandas.py`

### Day 2 — Data Cleaning & Preprocessing

**Status:** Completed

**Topics covered:**

- Identifying missing values.
- Handling missing values using `dropna()` and `fillna()`.
- Understanding duplicate records.
- Separating features (X) and target (y).
- Reading and exporting CSV files.
- Understanding basic data preprocessing workflows.

**Script:**

- `src/day2_missing_values.py`

### Day 3 — Exploratory Data Analysis (EDA)

**Status:** Completed

**Topics covered:**

- Dataset inspection using `head()`, `info()`, and `describe()`.
- Understanding statistical distributions.
- Correlation analysis.
- Data visualization using Matplotlib.
- Understanding feature distributions and target class imbalance.
- Introduction to classification evaluation metrics.

**Script:**

- `src/day3_eda.py`

### Day 4 — Machine Learning Fundamentals

**Status:** Completed

**Topics covered:**

- Supervised Learning and binary classification.
- Reproducible synthetic dataset generation.
- Stratified train/test splitting.
- Feature scaling using StandardScaler.
- Scikit-learn preprocessing and classification pipelines.
- Logistic Regression model training.
- Model prediction and probability estimation.
- Majority-class baseline comparison.
- Classification reports and confusion matrices.
- Understanding decision thresholds and model evaluation trade-offs.

**Scripts:**

- `src/day4_generate_dataset.py`
- `src/day4_train_model.py`

**Key achievement:**

Implemented the first end-to-end Machine Learning classification workflow using 1,000 synthetic customer records.

### Day 5 — Model Comparison & Improvement

**Status:** Completed

**Topics covered:**

- Decision Tree classification.
- Random Forest classification.
- Majority-class baseline using DummyClassifier.
- Five-fold stratified cross-validation.
- Model comparison using multiple evaluation metrics.
- Training and validation accuracy analysis.
- Overfitting and model complexity.
- Decision Tree complexity constraints.
- Class weighting for imbalanced classification.
- Precision-recall trade-offs.
- Recall variability across validation folds.
- Handling undefined evaluation metrics.
- Evidence-based model selection.

**Script:**

- `src/day5_model_comparison.py`

**Key achievement:**

Improved mean validation recall from 46.64% to 72.61% and mean validation F1-score from 53.99% to 62.40% by introducing balanced class weights to Logistic Regression.

The improvement was achieved without changing the underlying classification algorithm.

### Day 6 — Model Optimization & Independent Evaluation

**Status:** Implementation completed

**Topics covered:**

- Out-of-fold probability estimates and threshold tuning.
- Precision-recall curves, Average Precision, and F2-score.
- Constraint-based selection and data leakage prevention.
- Independent synthetic evaluation with a locked configuration.

**Scripts:**

- `src/day6_model_optimization.py`
- `src/day6_independent_evaluation.py`

**Key achievement:** Improved pooled OOF recall from 46.62% to 76.32%, then achieved 74.73% recall and 51.50% precision on a new synthetic evaluation dataset.

## Dataset

This project uses entirely synthetic customer churn datasets created for educational purposes and reproducible experimentation.

### Dataset Versions

| Dataset | Records | Input Features | Purpose |
|---|---:|---:|---|
| `customer_churn.csv` | 5 | 2 | Python, preprocessing, and EDA fundamentals |
| `customer_churn_v2.csv` | 1,000 | 3 | Model development and final training |
| `customer_churn_evaluation.csv` | 1,000 | 3 | Independent synthetic evaluation |

### Dataset Schema

| Column | Description | Role |
|---|---|---|
| customer | Unique customer identifier | Identifier |
| age | Customer age | Input feature |
| monthly_bill | Monthly customer bill | Input feature |
| tenure_months | Subscription duration in months | Input feature (v2 and evaluation) |
| churn | 0 = Not Churn, 1 = Churn | Target |

### Dataset v2 Statistics

| Metric | Value |
|---|---:|
| Total records | 1,000 |
| Input features | 3 |
| Missing values | 0 |
| Not churn | 668 (66.8%) |
| Churn | 332 (33.2%) |
| Random seed | 42 |

The dataset contains moderate class imbalance, with approximately twice as many non-churn customers as churn customers.

### Independent Evaluation Dataset

| Metric | Value |
|---|---:|
| Total records | 1,000 |
| Not churn | 632 (63.2%) |
| Churn | 368 (36.8%) |
| Random seed | 2026 |

Generated using the same underlying mechanism as the development dataset, but a different seed. This evaluates generalization to a new synthetic sample, not real-world distribution shift.

### Synthetic Data Generation

The second dataset uses predefined probabilistic relationships between customer characteristics and churn behavior.

```python
logits = (
    -1.0
    + 0.000008 * (monthly_bill - 250000)
    - 0.04 * (tenure_months - 24)
    + 0.01 * (age - 40)
)

probability = 1 / (1 + np.exp(-logits))
```

Churn labels are generated through random sampling using the calculated probabilities.

The underlying data generation process resembles a logistic relationship, which may favor Logistic Regression over more complex classification algorithms.

A fixed random seed supports reproducible dataset generation.

No real customer information, confidential company data, or production datasets are used.

## Machine Learning Implementation

### Training Configuration

| Parameter | Configuration |
|---|---|
| Training samples | 800 |
| Testing samples | 200 |
| Train/test ratio | 80/20 |
| Random state | 42 |
| Stratified split | Enabled |
| Cross-validation | StratifiedKFold |
| Number of folds | 5 |
| Cross-validation shuffle | Enabled |
| Training samples per fold | 640 |
| Validation samples per fold | 160 |
| Default decision threshold | 0.5 |
| Selected decision threshold | 0.45 |
| Final training records | 1,000 |
| Independent evaluation records | 1,000 |

### Candidate Models

| Model | Configuration |
|---|---|
| Majority Baseline | DummyClassifier, strategy=most_frequent |
| Logistic Regression | StandardScaler, max_iter=1000 |
| Logistic Regression Balanced | StandardScaler, max_iter=1000, class_weight=balanced |
| Decision Tree | Unrestricted depth, random_state=42 |
| Decision Tree Limited | max_depth=5, min_samples_leaf=10, random_state=42 |
| Random Forest | n_estimators=100, random_state=42 |

### Initial Preprocessing Pipeline

```python
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])
```

Preprocessing and classification are combined into a single pipeline.

The scaler learns its statistics exclusively from the training data, reducing the risk of preprocessing-related data leakage and ensuring consistent feature transformations during inference.

### Cross-Validation

```python
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
```

Model comparison is performed exclusively on the 800 training records.

Each candidate configuration is evaluated across five different training-validation partitions.

Stratification helps maintain similar target class proportions across folds.

The 200-record test partition is excluded from Day 5 model selection. However, it was previously evaluated during Day 4 and should not be treated as a completely untouched final holdout.

### Evaluation Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall correct predictions |
| Precision | Measures correctness of positive predictions |
| Recall | Measures detection of actual churn customers |
| F1-score | Balances precision and recall |
| F2-score | Emphasizes recall |
| Average Precision | Summarizes precision-recall ranking performance |
| Recall standard deviation | Measures recall variability across folds |
| Accuracy gap | Compares training and validation accuracy |

The experimental model selection objective prioritizes churn recall while maintaining a reasonable balance between precision and recall.

## Experiment Results

### Day 4 — Initial Logistic Regression

The initial model was evaluated using the 200-record test partition.

| Metric | Result |
|---|---:|
| Model accuracy | 71.00% |
| Majority-class baseline | 67.00% |
| Absolute improvement | +4 percentage points |
| Churn precision | 57.41% |
| Churn recall | 46.97% |
| Churn F1-score | 51.67% |
| Correct predictions | 142 / 200 |

#### Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Not Churn (0) | 0.76 | 0.83 | 0.79 | 134 |
| Churn (1) | 0.57 | 0.47 | 0.52 | 66 |
| Macro Average | 0.67 | 0.65 | 0.65 | 200 |
| Weighted Average | 0.70 | 0.71 | 0.70 | 200 |

#### Confusion Matrix

| Actual / Predicted | Not Churn | Churn |
|---|---:|---:|
| Not Churn | 111 (TN) | 23 (FP) |
| Churn | 35 (FN) | 31 (TP) |

#### Evaluation Findings

The Logistic Regression model outperformed the majority-class baseline on the test dataset.

However, the model successfully identified only 31 out of 66 actual churn cases, resulting in a churn recall of approximately 47%.

The relatively high number of false negatives highlighted the limitations of using accuracy as the sole evaluation metric and motivated further experimentation.

#### Sample Predictions

| Feature | Customer A | Customer B |
|---|---:|---:|
| Age | 25 | 45 |
| Monthly bill | 450,000 | 100,000 |
| Tenure (months) | 3 | 48 |
| Predicted class | Churn | Not Churn |
| Estimated churn probability | 80.66% | 5.11% |

These predictions were generated by the original Day 4 Logistic Regression model using hypothetical customer profiles.

The reported probabilities are model estimates rather than guaranteed customer outcomes.

### Day 5 — Model Comparison

Six candidate configurations were evaluated using five-fold stratified cross-validation on the training partition.

#### Validation Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression Balanced | 70.87% | 55.15% | **72.61%** | **62.40%** |
| Logistic Regression | **73.50%** | **65.49%** | 46.64% | 53.99% |
| Random Forest | 71.75% | 60.72% | 45.14% | 51.37% |
| Decision Tree | 65.62% | 48.55% | 50.40% | 49.32% |
| Decision Tree Limited | 69.00% | 55.13% | 39.84% | 45.70% |
| Majority Baseline | 66.75% | 0.00% | 0.00% | 0.00% |

All values represent mean validation scores across five folds.

Undefined precision for the majority-class baseline is explicitly represented as zero because the model does not predict positive samples.

#### Overfitting Analysis

| Model | Training Accuracy | Validation Accuracy | Accuracy Gap |
|---|---:|---:|---:|
| Decision Tree | 100.00% | 65.62% | 34.38 pp |
| Random Forest | 100.00% | 71.75% | 28.25 pp |
| Decision Tree Limited | 77.81% | 69.00% | 8.81 pp |
| Logistic Regression | 74.53% | 73.50% | 1.03 pp |
| Logistic Regression Balanced | 70.50% | 70.87% | -0.37 pp |
| Majority Baseline | 66.75% | 66.75% | 0.00 pp |

The unrestricted Decision Tree and Random Forest configurations demonstrated substantial training-validation accuracy gaps.

Limiting Decision Tree complexity reduced its accuracy gap from 34.38 to 8.81 percentage points. However, the constrained configuration also produced lower recall and F1-score.

Logistic Regression achieved stronger overall validation performance with a substantially smaller accuracy gap.

A small accuracy gap alone does not establish that a model is free from overfitting.

#### Class Weight Experiment

Balanced class weighting was introduced to improve minority-class detection.

```python
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])
```

Class weighting adjusts the contribution of each class to the training objective based on its frequency.

Unlike oversampling or undersampling, this approach does not modify the number of training records.

Class weights are calculated independently from the training data within each cross-validation fold.

#### Model Improvement Results

| Metric | Original | Balanced | Change |
|---|---:|---:|---:|
| Validation accuracy | 73.50% | 70.87% | -2.63 pp |
| Churn precision | 65.49% | 55.15% | -10.34 pp |
| Churn recall | 46.64% | 72.61% | **+25.97 pp** |
| Churn F1-score | 53.99% | 62.40% | **+8.41 pp** |
| Recall standard deviation | 5.15 pp | 7.97 pp | +2.82 pp |
| Accuracy gap | 1.03 pp | -0.37 pp | -1.40 pp |

Class weighting improved mean validation recall by approximately 55.68% relative to the original Logistic Regression configuration.

The improvement came with reduced precision and accuracy, demonstrating an important trade-off in imbalanced classification.

Recall also became more variable across validation folds.

#### Key Findings

- More complex algorithms do not necessarily produce better validation performance.
- Unrestricted tree-based configurations showed substantial indications of overfitting.
- Limiting model complexity reduced the training-validation accuracy gap but did not improve every evaluation metric.
- Class weighting improved minority-class detection without changing the underlying algorithm or dataset size.
- Model selection should consider the intended business objective rather than accuracy alone.
- The synthetic dataset generation process may contribute to the stronger performance of Logistic Regression.

### Day 6 — Model Optimization

Two Logistic Regression candidates (ordinary and balanced) were evaluated using pooled out-of-fold probabilities from five-fold stratified cross-validation on 800 records. Each candidate was evaluated at 17 thresholds from 0.10 to 0.90 in increments of 0.05.

The selection objective was to maximize F2-score subject to an experimental minimum precision of 50%, breaking ties by precision and then recall.

| Metric | Ordinary LR (0.50) | Balanced LR (0.50) | Balanced LR (0.45) |
|---|---:|---:|---:|
| Accuracy | 73.50% | 70.87% | 67.25% |
| Precision | 63.92% | 54.67% | 50.50% |
| Recall | 46.62% | 72.56% | 76.32% |
| F1-score | 53.91% | 62.36% | 60.78% |
| F2-score | 49.28% | 68.10% | 69.24% |
| False negatives | 142 | 73 | 63 |
| False positives | 70 | 160 | 199 |

Recall improved by 29.70 percentage points and false negatives decreased by 55.63% relative to ordinary Logistic Regression at threshold 0.50, at the cost of additional false positives.

#### Top Eligible Configurations

| Model | Threshold | Precision | Recall | F2-score |
|---|---:|---:|---:|---:|
| Balanced LR | 0.45 | 50.50% | 76.32% | 69.24% |
| Ordinary LR | 0.30 | 51.41% | 75.56% | 69.07% |
| Balanced LR | 0.50 | 54.67% | 72.56% | 68.10% |
| Ordinary LR | 0.35 | 55.13% | 70.68% | 66.90% |
| Balanced LR | 0.55 | 56.17% | 65.04% | 63.05% |

Balanced LR at threshold 0.30 achieved F2 of 75.37%, but failed the precision constraint (44.34%). The top two eligible configurations differ by only 0.17 pp in F2; statistical superiority has not been established.

Average Precision was 0.6426 for ordinary LR and 0.6433 for balanced LR, suggesting similar ranking performance despite different default operating points. Probability calibration was not evaluated.

### Selected Model Configuration

| Parameter | Value |
|---|---|
| Preprocessing | StandardScaler |
| Algorithm | Logistic Regression |
| Class weight | balanced |
| Maximum iterations | 1000 |
| Decision threshold | 0.45 |
| Selection objective | F2-score |
| Minimum precision | 50% (educational constraint) |

This configuration was locked before independent evaluation and refitted on all 1,000 original development records.

### Independent Evaluation

| Metric | Selected OOF | Independent | Change |
|---|---:|---:|---:|
| Accuracy | 67.25% | 64.80% | -2.45 pp |
| Precision | 50.50% | 51.50% | +1.00 pp |
| Recall | 76.32% | 74.73% | -1.59 pp |
| F1-score | 60.78% | 60.98% | +0.20 pp |
| F2-score | 69.24% | 68.54% | -0.70 pp |
| Average Precision | 64.33% | 71.25% | +6.92 pp |

**Precision requirement: PASS.** The configuration exceeded the 50% minimum by 1.50 pp without further tuning.

#### Independent Confusion Matrix

| Actual / Predicted | Not Churn | Churn |
|---|---:|---:|
| Not Churn | 373 (TN) | 259 (FP) |
| Churn | 93 (FN) | 275 (TP) |

The model detected 275 of 368 actual churn cases and incorrectly flagged 259 non-churn customers. Accuracy exceeded the independent majority-class baseline of 63.20% by only 1.60 pp.

The recall-oriented objective accepts lower accuracy and additional false positives. Actual retention costs and intervention effectiveness have not been measured.

### Evaluation Methodology Note

- Day 4: single 200-record holdout evaluation.
- Day 5: mean metrics across five validation folds on 800 records.
- Day 6: pooled OOF metrics on the same 800 records for model and threshold selection.
- Independent evaluation: a new 1,000-record synthetic sample, after refitting the locked configuration on all development records.

These evaluation methods are not interchangeable. OOF selection metrics may be optimistic. Differences in Average Precision between OOF and independent evaluation may reflect class prevalence, training size, and sampling variation, not solely improved model quality.

The selected model has not yet been serialized or deployed.

## Engineering Principles

This project emphasizes the following engineering practices:

- **Documentation-driven learning:** Use official technical documentation as the primary learning reference.
- **Reproducibility:** Use controlled random seeds and documented dependencies.
- **Data leakage prevention:** Fit preprocessing transformations exclusively on training data.
- **Pipeline consistency:** Combine preprocessing and classification into a reusable workflow.
- **Baseline comparison:** Evaluate trained models against simple reference strategies.
- **Controlled experimentation:** Compare model configurations using consistent data partitions and evaluation metrics.
- **Generalization analysis:** Investigate differences between training and validation performance.
- **Business-oriented evaluation:** Select evaluation metrics according to the intended objective and potential impact of prediction errors.
- **Incremental development:** Introduce new capabilities through small, documented implementation milestones.
- **Transparent reporting:** Document experiment results, limitations, and unresolved engineering challenges.
- **Evaluation isolation:** Separate model selection from final independent performance evaluation.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/hybrid-ai-customer-churn.git
cd hybrid-ai-customer-churn
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run the learning scripts

**Day 1 — Fundamentals**

```bash
python src/day01_numpy.py
python src/day01_pandas.py
```

**Day 2 — Data Cleaning**

```bash
python src/day2_missing_values.py
```

**Day 3 — Exploratory Data Analysis**

```bash
python src/day3_eda.py
```

**Day 4 — Machine Learning**

Generate the synthetic dataset:

```bash
python src/day4_generate_dataset.py
```

Train and evaluate the initial classification model:

```bash
python src/day4_train_model.py
```

The training script outputs:

- Dataset split.
- Model accuracy.
- Majority-class baseline.
- Classification report.
- Confusion matrix.
- Sample customer predictions.

**Day 5 — Model Comparison**

```bash
python src/day5_model_comparison.py
```

The model comparison script evaluates six candidate configurations and reports:

- Mean training accuracy.
- Mean validation accuracy.
- Mean validation precision.
- Mean validation recall.
- Mean validation F1-score.
- Recall standard deviation.
- Training-validation accuracy gap.

The results are sorted by mean validation recall.

**Day 6 — Model Optimization and Independent Evaluation**

```bash
python src/day6_model_optimization.py
python src/day6_independent_evaluation.py
```

The optimization script reports 34 configurations, selects an eligible operating point, and displays precision-recall and threshold-analysis plots. Close each plot window to continue execution. The independent evaluation script generates `data/customer_churn_evaluation.csv`, refits the locked configuration, and reports independent metrics and the precision constraint check.

Do not tune the configuration using the independent evaluation results. A new untouched evaluation sample would be needed after further selection.

## Current Limitations

- All datasets are synthetic and do not represent verified real-world customer behavior.
- The synthetic data generation process may favor Logistic Regression.
- Only a limited number of classification configurations have been evaluated.
- OOF scores were used for selection and may be optimistic; independent confirmation is limited to one synthetic sample from the same generating process.
- The original test partition was previously inspected during Day 4.
- Hyperparameter optimization has not been performed.
- Threshold optimization was limited to 17 discrete candidates per model.
- Statistical confidence intervals and repeated independent evaluations have not been performed.
- Independent precision exceeded the experimental constraint by only 1.50 pp.
- Distribution shift and real-world generalization have not been evaluated.
- Probability calibration has not been evaluated.
- The selected model still misses a proportion of actual churn cases.
- Improved recall comes with reduced precision.
- Business-specific false-positive and false-negative costs have not been established.
- Model serialization and API deployment have not been implemented.
- Experiment tracking and model registry integration have not been implemented.
- Production readiness has not been established.

The current implementation is an educational Machine Learning experimentation project, not a production-ready customer churn prediction system.

## Roadmap

### Phase 1 — Machine Learning Foundations

- [x] Day 1 — Python, NumPy & Pandas Fundamentals
- [x] Day 2 — Data Cleaning & Preprocessing
- [x] Day 3 — Exploratory Data Analysis
- [x] Day 4 — Machine Learning Fundamentals
- [x] Synthetic Dataset Generation
- [x] Preprocessing and Classification Pipeline
- [x] Logistic Regression Classification Model
- [x] Initial Model Evaluation
- [x] Day 5 — Model Comparison & Improvement
- [x] Decision Tree and Random Forest
- [x] Majority-Class Baseline
- [x] Stratified Cross-Validation
- [x] Overfitting Analysis
- [x] Class Weighting
- [x] Initial Model Candidate Selection
- [x] Day 6 — Model Optimization
- [x] Decision Threshold Tuning
- [x] Precision-Recall Trade-off Analysis
- [x] Out-of-Fold Prediction Evaluation
- [x] Extended Data Leakage Prevention
- [x] Independent Model Evaluation

- [ ] Final Machine Learning Fundamentals assessment

### Phase 2 — Model Serving & MLOps Fundamentals

- [ ] Model Serialization with Joblib
- [ ] FastAPI Prediction API
- [ ] Input Validation
- [ ] Model Inference Testing
- [ ] API Documentation
- [ ] Application Logging
- [ ] Project Refactoring
- [ ] Experiment Tracking with MLflow
- [ ] Model Versioning Fundamentals
- [ ] Model Registry Fundamentals
- [ ] Deployment Configuration

### Phase 3 — Advanced MLOps Engineering

- [ ] Dataset Versioning
- [ ] Automated Training Pipelines
- [ ] CI/CD for Machine Learning
- [ ] Containerized Model Serving
- [ ] Kubernetes Model Serving
- [ ] Model Monitoring
- [ ] Data and Model Drift Detection
- [ ] Automated Retraining Workflows
- [ ] Model Lifecycle Management

Advanced MLOps development is planned for a later stage of the broader Hybrid AI Engineering learning journey.

### Broader Hybrid AI Engineering Roadmap

```mermaid
flowchart TD
    A[Machine Learning Fundamentals] --> B[MLOps Fundamentals]
    B --> C[Deep Learning and Transformer Fundamentals]
    C --> D[Generative AI Engineering]
    D --> E[AI Agent Engineering]
    E --> F[Harness Engineering]
    F --> G[Advanced MLOps and LLMOps]
    G --> H[Hybrid AI Engineering]

    classDef current fill:#2563eb,color:#ffffff,stroke:#2563eb
    class A current
```

The knowledge gained from this project will support future engineering projects in:

- Generative AI and Large Language Models.
- Retrieval-Augmented Generation (RAG).
- AI Agent Development.
- Harness Engineering.
- Model Context Protocol (MCP).
- AI Gateway and Model Routing.
- AI Observability and Evaluation.
- Production AI Infrastructure.

These areas represent the broader learning direction and are not implemented capabilities of the current customer churn project.

Generative AI and agent engineering capabilities will be explored through separate projects after establishing Machine Learning and MLOps fundamentals.

## Learning Documentation

Detailed learning notes include technical explanations, implementation details, experiment results, engineering lessons, and official documentation references.

| Document | Coverage |
|---|---|
| [Day 1–3 Learning Notes](LEARNING_NOTES_DAY_01-03.md) | Python, NumPy, Pandas, data preprocessing, and EDA |
| [Day 4 Learning Notes](LEARNING_NOTES_DAY_04.md) | Machine Learning pipelines, Logistic Regression, and model evaluation |
| [Day 5 Learning Notes](LEARNING_NOTES_DAY_05.md) | Decision Tree, Random Forest, cross-validation, overfitting, class weighting, and model selection |
| [Day 6 Learning Notes](LEARNING_NOTES_DAY_06.md) | OOF predictions, threshold optimization, F2-score, and independent evaluation |

## Official Documentation

### Programming and Data Processing

- [Python Documentation](https://docs.python.org/3/)
- [NumPy Documentation](https://numpy.org/doc/stable/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)

### Machine Learning

- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Train/Test Split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)
- [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html)
- [Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
- [Ensemble Methods and Random Forest](https://scikit-learn.org/stable/modules/ensemble.html)
- [DummyClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html)
- [Cross-Validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [StratifiedKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html)
- [Cross Validate](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_validate.html)
- [Class Weight Computation](https://scikit-learn.org/stable/modules/generated/sklearn.utils.class_weight.compute_class_weight.html)
- [Make Scorer](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.make_scorer.html)
- [Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Decision Threshold Tuning](https://scikit-learn.org/stable/modules/classification_threshold.html)
- [Out-of-Fold Predictions](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_predict.html)
- [F-beta Score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.fbeta_score.html)
- [Precision-Recall Curve](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html)
- [Average Precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)
- [Probability Calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [Common Pitfalls and Recommended Practices](https://scikit-learn.org/stable/common_pitfalls.html)

### Upcoming Technologies

- [Joblib Documentation](https://joblib.readthedocs.io/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [DVC Documentation](https://dvc.org/doc)

## Project Status

**Machine Learning Fundamentals — Implementation Completed; Final Assessment Pending**

### Current Milestone

Day 6 — Model Optimization and Independent Evaluation.

The selected balanced Logistic Regression configuration with threshold 0.45 achieved 74.73% recall and 51.50% precision on 1,000 independently generated synthetic records. The experimental precision requirement was met. The project remains educational and is not production-ready.

### Next Milestone

Day 7 — Model Serialization and FastAPI Serving, after documentation, portfolio publication, and the final fundamentals assessment.

Planned work includes persisting the fitted pipeline and inference threshold, loading the artifact without retraining, implementing a prediction API, and validating inference behavior.

---

**Learning by building, experimenting, and documenting.**