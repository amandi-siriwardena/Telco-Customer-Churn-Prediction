"""Evaluation helpers shared by the model notebooks (Lecture 9: evaluation metrics)."""
import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, classification_report,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from src.preprocessing import FIGURES_DIR, METRICS_DIR, RANDOM_STATE

# Stratified 5-fold CV keeps the churn ratio in every fold (Lecture 9: Stratified K-Fold)
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Primary metric used for tuning and model selection. Churn is the minority class (26.5%),
# so accuracy is misleading; F1 balances catching churners (recall) against false alarms
# (precision). ROC-AUC is reported as a threshold-independent secondary metric.
PRIMARY_METRIC = "f1"
SCORING = {"f1": "f1", "recall": "recall", "precision": "precision",
           "roc_auc": "roc_auc", "accuracy": "accuracy"}


def evaluate(model, X, y, name):
    """Return the main classification metrics for the positive (churn) class."""
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    return {
        "model": name,
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
        "roc_auc": roc_auc_score(y, y_prob),
    }


def print_report(model, X, y):
    print(classification_report(y, model.predict(X), target_names=["No churn", "Churn"], digits=3))


def plot_confusion(model, X, y, title, filename=None, ax=None):
    disp = ConfusionMatrixDisplay.from_estimator(
        model, X, y, display_labels=["No churn", "Churn"], cmap="Blues", colorbar=False, ax=ax)
    disp.ax_.set_title(title)
    if filename:
        save_fig(disp.figure_, filename)
    return disp


def plot_roc(models, X, y, title="ROC curves", filename=None):
    """models: dict name -> fitted estimator."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, m in models.items():
        RocCurveDisplay.from_estimator(m, X, y, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.5)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    if filename:
        save_fig(fig, filename)
    return fig


def cv_results_table(search, top=10):
    """Top-n hyperparameter combinations from a fitted GridSearchCV/RandomizedSearchCV."""
    res = pd.DataFrame(search.cv_results_)
    cols = ["params"] + [c for c in res.columns if c.startswith("mean_test_")] + ["rank_test_" + PRIMARY_METRIC]
    return res[cols].sort_values("rank_test_" + PRIMARY_METRIC).head(top).reset_index(drop=True)


def save_fig(fig, filename):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")


def save_metrics(rows, filename):
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / filename, index=False)
    return df


def save_params(params, filename):
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_DIR / filename, "w") as f:
        json.dump({k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                   for k, v in params.items()}, f, indent=2)
