# Hybrid AI Customer Churn

A hands-on learning project focused on developing a customer churn prediction system while exploring the foundations of Machine Learning, MLOps, and AI Engineering.

This repository documents my learning journey toward becoming a **Hybrid AI Engineer**, starting with Python programming, data processing, and exploratory data analysis (EDA), then progressing toward Machine Learning model development and production AI workflows.

## Project Objectives

- Build a strong foundation in Python for AI and Machine Learning.
- Understand data cleaning and preprocessing techniques.
- Perform Exploratory Data Analysis (EDA) to identify patterns and relationships in datasets.
- Understand customer churn behavior and class imbalance.
- Develop and evaluate a Machine Learning classification model.
- Explore model deployment, automation, and MLOps practices.
- Gradually expand into Generative AI, AI Agents, and Harness Engineering.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical computing and array operations |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data visualization |
| Scikit-learn | Machine Learning algorithms and evaluation |
| Joblib | Model serialization |

## Project Structure

```text
hybrid-ai-customer-churn/
├── .gitignore
├── README.md
├── LEARNING_NOTES_DAY_01-03.md
├── data/
│   └── customer_churn.csv
├── notebooks/
├── src/
│   ├── day01_numpy.py
│   ├── day01_pandas.py
│   ├── day2_missing_values.py
│   └── day3_eda.py
└── requirements.txt
```

## Learning Progress

### Day 1 — Python, NumPy & Pandas Fundamentals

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

## Dataset

This project currently uses a small synthetic customer churn dataset created for learning and experimentation.

| Feature | Description |
|---|---|
| customer | Customer identifier |
| age | Customer age |
| monthly_bill | Monthly customer bill |
| churn | Target variable (0 = Not Churn, 1 = Churn) |

No real customer information, confidential company data, or production datasets are used.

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

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the learning scripts

```powershell
python src/day01_numpy.py
python src/day01_pandas.py
python src/day2_missing_values.py
python src/day3_eda.py
```

> Make sure the scripts use the correct dataset path: `data/customer_churn.csv`.

## Roadmap

The project will evolve through several learning milestones:

- [x] Day 1 — Python, NumPy & Pandas Fundamentals
- [x] Day 2 — Data Cleaning & Preprocessing
- [x] Day 3 — Exploratory Data Analysis (EDA)
- [ ] Machine Learning Fundamentals
- [ ] Customer Churn Classification Model
- [ ] Model Evaluation and Optimization
- [ ] Model Serialization
- [ ] Prediction API Development
- [ ] MLOps Fundamentals and Workflows
- [ ] Generative AI and Retrieval-Augmented Generation (RAG)
- [ ] AI Agents and Harness Engineering
- [ ] Production AI Infrastructure

## Project Status

**In Progress — Learning and Development**

This repository is continuously updated as I progress through the Hybrid AI Engineer learning roadmap. Each milestone includes practical implementation, experimentation, and technical documentation.

---

**Learning by building, experimenting, and documenting.**