# Hybrid AI Customer Churn

A hands-on engineering project focused on building a customer churn prediction system while exploring the foundations of Machine Learning, MLOps, and AI Engineering.

This repository documents my learning journey toward becoming a **Hybrid AI Engineer**, starting with Python programming, data processing, and exploratory data analysis (EDA), then progressing toward model development, evaluation, deployment, and production-oriented AI workflows.

The project follows a documentation-driven, project-based learning approach, combining practical implementation with experimentation and engineering best practices.

## Project Objectives

- Build a strong foundation in Python for AI and Machine Learning.
- Understand data cleaning and preprocessing techniques.
- Perform Exploratory Data Analysis (EDA).
- Understand customer churn behavior and class imbalance.
- Develop and evaluate Machine Learning classification models.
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
| Scikit-learn | Preprocessing, model training, prediction, and evaluation |
| Joblib | Planned model serialization |
| Git | Source control and experiment documentation |

## Machine Learning Architecture

```mermaid
flowchart TD
    A[Synthetic Customer Dataset] --> B[Feature and Target Separation]
    B --> C[Stratified Train/Test Split]
    C --> D[Training Dataset]
    C --> E[Testing Dataset]

    subgraph Pipeline[Scikit-learn Pipeline]
        F[StandardScaler]
        G[Logistic Regression]
        F --> G
    end

    D --> F
    E --> H[Model Prediction]
    G --> H
    H --> I[Model Evaluation]
    I --> J[Classification Report]
    I --> K[Confusion Matrix]
    I --> L[Baseline Comparison]

    M[New Customer Data] --> N[Trained Pipeline]
    G -. Fitted pipeline .-> N
    N --> O[Churn Prediction and Probability]
```

The current implementation combines feature preprocessing and classification within a Scikit-learn Pipeline to ensure consistent transformations during training and inference.

## Project Structure

```text
hybrid-ai-customer-churn/
├── .gitignore
├── README.md
├── LEARNING_NOTES_DAY_01-03.md
├── LEARNING_NOTES_DAY_04.md
├── data/
│   ├── customer_churn.csv
│   └── customer_churn_v2.csv
├── notebooks/
├── src/
│   ├── day01_numpy.py
│   ├── day01_pandas.py
│   ├── day2_missing_values.py
│   ├── day3_eda.py
│   ├── day4_generate_dataset.py
│   └── day4_train_model.py
└── requirements.txt
```

## Learning Progress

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
- Introduction to classification evaluation metrics:
  - Accuracy
  - Precision
  - Recall
  - F1-score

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

## Dataset

This project uses entirely synthetic customer churn datasets created for educational purposes and reproducible experimentation.

### Dataset Versions

| Dataset | Records | Input Features | Purpose |
|---|---:|---:|---|
| `customer_churn.csv` | 5 | 2 | Python, preprocessing, and EDA fundamentals |
| `customer_churn_v2.csv` | 1,000 | 3 | Model training and evaluation |

### Dataset Schema

| Column | Description | Role |
|---|---|---|
| customer | Unique customer identifier | Identifier |
| age | Customer age | Input feature |
| monthly_bill | Monthly customer bill | Input feature |
| tenure_months | Subscription duration in months | Input feature (v2 only) |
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

The second dataset uses predefined probabilistic relationships between customer characteristics and churn behavior. A fixed random seed supports reproducible dataset generation.

No real customer information, confidential company data, or production datasets are used.

## Machine Learning Implementation

### Training Configuration

| Parameter | Configuration |
|---|---|
| Algorithm | Logistic Regression |
| Preprocessing | StandardScaler |
| Training samples | 800 |
| Testing samples | 200 |
| Train/test ratio | 80/20 |
| Random state | 42 |
| Stratified split | Enabled |
| Maximum iterations | 1,000 |
| Default decision threshold | 0.5 |

### Preprocessing Pipeline

```python
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])
```

Preprocessing and classification are combined into a single pipeline.

The scaler learns its statistics exclusively from the training data, reducing the risk of preprocessing-related data leakage and ensuring consistent feature transformations during inference.

## Experiment Results

### Logistic Regression — Initial Model

| Metric | Result |
|---|---:|
| Model accuracy | 71.00% |
| Majority-class baseline | 67.00% |
| Absolute improvement | +4 percentage points |
| Churn precision | 57.41% |
| Churn recall | 46.97% |
| Churn F1-score | 51.67% |
| Correct predictions | 142 / 200 |

### Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Not Churn (0) | 0.76 | 0.83 | 0.79 | 134 |
| Churn (1) | 0.57 | 0.47 | 0.52 | 66 |
| Macro Average | 0.67 | 0.65 | 0.65 | 200 |
| Weighted Average | 0.70 | 0.71 | 0.70 | 200 |

### Confusion Matrix

| Actual / Predicted | Not Churn | Churn |
|---|---:|---:|
| Not Churn | 111 (TN) | 23 (FP) |
| Churn | 35 (FN) | 31 (TP) |

### Evaluation Findings

The Logistic Regression model outperformed the majority-class baseline on the current test dataset.

However, the model successfully identified only 31 out of 66 actual churn cases, resulting in a churn recall of approximately 47%.

The relatively high number of false negatives highlights the limitations of using accuracy as the sole evaluation metric.

Further experiments will investigate model selection, cross-validation, class weighting, and decision threshold optimization.

### Sample Predictions

| Feature | Customer A | Customer B |
|---|---:|---:|
| Age | 25 | 45 |
| Monthly bill | 450,000 | 100,000 |
| Tenure (months) | 3 | 48 |
| Predicted class | Churn | Not Churn |
| Estimated churn probability | 80.66% | 5.11% |

These predictions are generated from hypothetical customer profiles and are intended to demonstrate the inference workflow.

The reported probabilities are model estimates rather than guaranteed customer outcomes.

## Engineering Principles

This project emphasizes the following engineering practices:

- **Documentation-driven learning:** Use official technical documentation as the primary learning reference.
- **Reproducibility:** Use controlled random seeds and documented dependencies.
- **Data leakage prevention:** Fit preprocessing transformations exclusively on training data.
- **Pipeline consistency:** Combine preprocessing and classification into a reusable workflow.
- **Baseline comparison:** Evaluate trained models against simple reference strategies.
- **Business-oriented evaluation:** Select evaluation metrics according to the cost and impact of prediction errors.
- **Incremental development:** Introduce new capabilities through small, documented implementation milestones.
- **Transparent reporting:** Document experiment results, limitations, and unresolved engineering challenges.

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

Train and evaluate the classification model:

```bash
python src/day4_train_model.py
```

The training script outputs the dataset split, model accuracy, majority-class baseline, classification report, confusion matrix, and sample customer predictions.

## Current Limitations

- All datasets are synthetic and do not represent verified real-world customer behavior.
- Only Logistic Regression has been evaluated.
- Model evaluation is based on a single train/test split.
- Churn recall remains relatively low.
- Cross-validation has not been implemented.
- Hyperparameter optimization has not been performed.
- Class weighting and decision threshold tuning have not been evaluated.
- Model serialization and API deployment have not been implemented.
- Production readiness has not been established.

The current implementation is an educational baseline, not a production-ready customer churn prediction system.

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
- [ ] Decision Tree and Random Forest
- [ ] Model Comparison and Cross-Validation
- [ ] Overfitting and Underfitting Analysis
- [ ] Model Optimization
- [ ] Model Serialization

### Phase 2 — Model Serving

- [ ] FastAPI Prediction API
- [ ] Input Validation
- [ ] Model Inference Testing
- [ ] API Documentation
- [ ] Application Logging
- [ ] Deployment Configuration

### Phase 3 — MLOps Engineering

- [ ] Experiment Tracking with MLflow
- [ ] Dataset and Model Versioning
- [ ] Model Registry
- [ ] Automated Training Pipelines
- [ ] CI/CD for Machine Learning
- [ ] Model Monitoring
- [ ] Data and Model Drift Detection
- [ ] Automated Retraining Workflows

### Broader Hybrid AI Engineering Roadmap

The knowledge gained from this project will support future engineering projects in:

- Generative AI and Large Language Models
- Retrieval-Augmented Generation (RAG)
- AI Agent Development
- Harness Engineering
- Model Context Protocol (MCP)
- AI Gateway and Model Routing
- AI Observability and Evaluation
- Production AI Infrastructure

These areas represent the broader learning direction and are not implemented capabilities of the current customer churn project.

## Learning Documentation

Detailed learning notes include technical explanations, implementation details, experiment results, engineering lessons, and official documentation references.

| Document | Coverage |
|---|---|
| [Day 1–3 Learning Notes](LEARNING_NOTES_DAY_01-03.md) | Python, NumPy, Pandas, data preprocessing, and EDA |
| [Day 4 Learning Notes](LEARNING_NOTES_DAY_04.md) | Machine Learning pipelines, Logistic Regression, and model evaluation |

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
- [Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Decision Threshold Tuning](https://scikit-learn.org/stable/modules/classification_threshold.html)
- [Common Pitfalls and Recommended Practices](https://scikit-learn.org/stable/common_pitfalls.html)

### Upcoming Technologies

- [Joblib Documentation](https://joblib.readthedocs.io/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [DVC Documentation](https://dvc.org/doc)

## Project Status

**In Progress — Machine Learning Foundations**

The initial Machine Learning classification workflow has been implemented and evaluated using synthetic customer data.

The next milestone focuses on comparing classification algorithms, improving evaluation reliability, and establishing a foundation for model optimization and MLOps workflows.

---

**Learning by building, experimenting, and documenting.**