# CM2604 Machine Learning – Telco Customer Churn Prediction

Repository: https://github.com/amandi-siriwardena/Telco-Customer-Churn-Prediction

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
scripts/             builds the code appendix and the Word report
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

## Results (hold-out test set, 1,409 customers)

| Model (tuned) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| KNN (k=29, Manhattan, SMOTENC) | 0.709 | 0.472 | 0.802 | 0.594 | 0.817 |
| Logistic Regression (C=0.05, L2, balanced) | 0.743 | 0.510 | 0.786 | 0.619 | 0.840 |
| **Random Forest** (100 trees, depth 10, balanced) | **0.763** | **0.537** | 0.783 | **0.637** | **0.845** |

Models were tuned with `GridSearchCV` (stratified 5-fold CV, F1 for the churn class).
Baseline vs tuned results for every model are in `results/metrics/` and notebook 06.

## Building the report

```bash
pip install python-docx docxcompose    # extra libraries for building the Word report
python scripts/build_report.py          # needs pandoc; writes report/CM2604_Coursework_Report.docx
```

The build puts the IIT/RGU cover page (`report/cover_page.docx`) in front, collects all source
code into the appendix, and formats the report in Times New Roman (body 12 pt, sub-headings
14 pt, headings 16 pt, line spacing 1.15).
