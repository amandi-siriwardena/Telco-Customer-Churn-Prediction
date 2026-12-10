# CM2604 Machine Learning – Telco Customer Churn Prediction

Individual coursework (Part 01) for **CM2604 Machine Learning**, 2026/2027 Semester 1.

The goal is to predict whether a telecom customer will **churn** (cancel their service) as a
binary classification problem, and to compare three supervised learning algorithms:

* K-Nearest Neighbours (KNN)
* Logistic Regression
* Random Forest

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM sample data, via Kaggle).
7,043 customers, 21 columns (demographics, account information, subscribed services and the `Churn` label).
The original file is kept unchanged in `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`.

## Project structure

```
data/raw/            original Kaggle CSV (never edited)
data/processed/      cleaned train/test splits written by notebook 02
notebooks/           01_eda -> 06_model_comparison, run in order
src/                 shared preprocessing and evaluation code used by the notebooks
results/figures/     plots used in the report
results/metrics/     metric tables (CSV) used in the report
report/              report draft, ethics notes and source-code appendix
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in order: `01_eda` → `02_preprocessing` → `03_knn` → `04_logistic_regression`
→ `05_random_forest` → `06_model_comparison`. Notebooks 03–05 save the tuned models to `models/`
(ignored by Git), which notebook 06 loads.

All random processes use `random_state = 42` so results are reproducible.
