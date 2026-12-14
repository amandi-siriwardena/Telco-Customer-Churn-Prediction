## A.1 src/evaluation.py

```python
"""Evaluation helpers shared by the model notebooks."""
import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, classification_report,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from src.preprocessing import FIGURES_DIR, METRICS_DIR, RANDOM_STATE

# Stratified 5-fold CV keeps the churn ratio in every fold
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
```

## A.2 src/preprocessing.py

```python
"""Data loading, cleaning, feature engineering and preprocessing for the Telco churn data.

Shared by all notebooks so every model is trained on exactly the same corpus.
The cleaning steps follow a standard five-step data-cleaning process:
duplicates -> structural errors -> outliers -> missing values -> validation.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "Churn"

# Internet add-ons that protect or support the customer (used for feature engineering)
PROTECTION_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "NumProtectionServices"]
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]


def load_raw(path=RAW_PATH):
    """Read the original Kaggle CSV without any changes."""
    return pd.read_csv(path)


def clean(df):
    """Return a cleaned copy of the raw data.

    1. Drop `customerID` - a unique identifier carries no predictive information.
    2. Convert `TotalCharges` from text to numbers. 11 rows hold a blank string; all of them
       have tenure = 0 (brand-new customers who have not been billed yet), so the correct
       value is 0, not the mean.
    3. Fix structural inconsistencies: 'No internet service' / 'No phone service' mean the
       same thing as 'No' for an add-on service, so they are merged (InternetService and
       PhoneService still record whether the customer has the base service).
    4. Turn `SeniorCitizen` (0/1) into Yes/No so that it is treated as categorical.
    5. Encode the target: Churn Yes -> 1, No -> 0.
    """
    df = df.copy()
    df = df.drop(columns=["customerID"])

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0

    df = df.replace({"No internet service": "No", "No phone service": "No"})
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    return df


def add_features(df):
    """Feature engineering.

    NumProtectionServices - how many of the four protection/support add-ons
    (OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport) the customer has (0-4).
    EDA shows churn falls steadily as this count rises (about 57% with none vs 5% with all
    four among internet customers), so one ordinal count summarises four weak binary
    signals into one strong one, which is especially useful for distance-based KNN.
    """
    df = df.copy()
    df["NumProtectionServices"] = (df[PROTECTION_COLS] == "Yes").sum(axis=1)
    return df


def prepare_dataset(path=RAW_PATH):
    """Raw CSV -> cleaned, feature-engineered DataFrame."""
    return add_features(clean(load_raw(path)))


def split_data(df, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Stratified hold-out split so train and test keep the same churn rate (~26.5%)."""
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def save_splits(X_train, X_test, y_train, y_test, out_dir=PROCESSED_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{TARGET: y_train}).to_csv(out_dir / "train.csv", index=False)
    X_test.assign(**{TARGET: y_test}).to_csv(out_dir / "test.csv", index=False)


def load_splits(in_dir=PROCESSED_DIR):
    """Load the train/test files written by notebook 02."""
    train = pd.read_csv(in_dir / "train.csv")
    test = pd.read_csv(in_dir / "test.csv")
    feats = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    return train[feats], test[feats], train[TARGET], test[TARGET]


def build_preprocessor():
    """Encoding + scaling, fitted inside each model pipeline on training data only.

    * Numeric columns -> z-score standardisation. Essential for KNN, whose
      Euclidean distance would otherwise be dominated by TotalCharges (0-8,700), and it
      helps Logistic Regression's solver and regularisation.
    * Categorical columns -> one-hot encoding. Binary columns keep a single 0/1 column
      (drop='if_binary') to avoid redundant, perfectly correlated dummies.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def get_feature_names(fitted_preprocessor):
    return list(fitted_preprocessor.get_feature_names_out())


def build_scaler():
    """Stage 1 of the KNN pipeline: scale numeric columns, keep categories as text.

    Used so that SMOTENC can oversample *before* one-hot encoding: it then sees real category
    values and gives each synthetic customer an actual category (e.g. 'Two year'), instead of
    interpolating meaningless in-between values such as 0.37 in one-hot 0/1 columns.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", "passthrough", CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_encoder():
    """Stage 2 of the KNN pipeline: one-hot encode the categorical columns."""
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
```

## A.3 notebooks/01_eda.ipynb

```python
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

RAW_PATH = Path("../data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
FIGURES_DIR = Path("../results/figures")

sns.set_theme(style="whitegrid", palette="Set2")
pd.set_option("display.max_columns", 30)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

def save(fig, name):
    fig.savefig(FIGURES_DIR / name, dpi=150, bbox_inches="tight")

df = pd.read_csv(RAW_PATH)
print("Rows, columns:", df.shape)
df.head()

df.info()

for col in df.select_dtypes("object").columns.drop(["customerID", "TotalCharges"]):
    print(f"{col:17s} {sorted(df[col].unique())}")

print("Missing values (NaN):", df.isna().sum().sum())
blank_tc = df["TotalCharges"].str.strip() == ""
print("Blank TotalCharges strings:", blank_tc.sum())
print("Duplicate rows (incl. ID):", df.duplicated().sum())
print("Duplicate rows (excluding ID):", df.drop(columns="customerID").duplicated().sum())
df.loc[blank_tc, ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]]

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
df[num_cols].describe().T.round(2)

counts = df["Churn"].value_counts()
fig, ax = plt.subplots(figsize=(5, 4))
sns.countplot(data=df, x="Churn", order=["No", "Yes"], ax=ax)
for i, v in enumerate(counts[["No", "Yes"]]):
    ax.text(i, v + 50, f"{v} ({v / len(df):.1%})", ha="center")
ax.set_title("Class distribution of Churn")
save(fig, "eda_class_distribution.png")
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, col in zip(axes, num_cols):
    sns.histplot(data=df, x=col, hue="Churn", kde=True, stat="density", common_norm=False,
                 element="step", ax=ax)
    ax.set_title(f"{col} by churn")
plt.tight_layout()
save(fig, "eda_numeric_distributions.png")
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, num_cols):
    sns.boxplot(data=df, x="Churn", y=col, order=["No", "Yes"], ax=ax)
    ax.set_title(f"{col} by churn")
plt.tight_layout()
save(fig, "eda_numeric_boxplots.png")
plt.show()

df.groupby("Churn")[num_cols].median().round(1)

# Outlier check with the 1.5 x IQR rule (data-cleaning step 3)
for col in num_cols:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
    print(f"{col:15s} outliers: {n_out}")

cat_cols = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
            "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
overall = df["ChurnFlag"].mean()

fig, axes = plt.subplots(4, 4, figsize=(20, 18))
for ax, col in zip(axes.ravel(), cat_cols):
    rates = df.groupby(col)["ChurnFlag"].mean().sort_values(ascending=False)
    sns.barplot(x=rates.index.astype(str), y=rates.values, ax=ax)
    ax.axhline(overall, ls="--", c="grey", lw=1)
    ax.set_title(col)
    ax.set_ylabel("Churn rate")
    ax.set_xlabel("")
    ax.set_ylim(0, 0.6)
    ax.tick_params(axis="x", rotation=20)
plt.suptitle("Churn rate by category (dashed line = overall 26.5%)", y=1.0, fontsize=14)
plt.tight_layout()
save(fig, "eda_churn_rate_by_category.png")
plt.show()

summary = []
for col in cat_cols:
    g = df.groupby(col)["ChurnFlag"].agg(["mean", "size"])
    summary.append({"attribute": col, "highest churn group": g["mean"].idxmax(),
                    "highest rate": round(g["mean"].max(), 3),
                    "lowest churn group": g["mean"].idxmin(),
                    "lowest rate": round(g["mean"].min(), 3),
                    "spread": round(g["mean"].max() - g["mean"].min(), 3)})
pd.DataFrame(summary).sort_values("spread", ascending=False).reset_index(drop=True)

fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
for ax, col in zip(axes, ["Contract", "InternetService", "PaymentMethod"]):
    ct = pd.crosstab(df[col], df["Churn"], normalize="index")
    ct.plot(kind="barh", stacked=True, ax=ax, color=["#66c2a5", "#fc8d62"])
    ax.set_title(f"Churn share by {col}")
    ax.set_xlabel("Proportion")
    ax.legend(title="Churn", loc="lower right")
plt.tight_layout()
save(fig, "eda_key_drivers.png")
plt.show()

df["TenureGroup"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 60, 72],
                           labels=["0-12", "13-24", "25-48", "49-60", "61-72"])
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
sns.barplot(data=df, x="TenureGroup", y="ChurnFlag", hue="Contract", errorbar=None, ax=ax[0])
ax[0].set_title("Churn rate by tenure group and contract")
ax[0].set_ylabel("Churn rate")

internet = df[df["InternetService"] != "No"].copy()
internet["NumProtection"] = (internet[["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                                       "TechSupport"]] == "Yes").sum(axis=1)
sns.barplot(data=internet, x="NumProtection", y="ChurnFlag", errorbar=None, ax=ax[1], color="#8da0cb")
ax[1].set_title("Churn rate by number of protection/support add-ons\n(internet customers)")
ax[1].set_xlabel("Number of add-ons (security, backup, device protection, tech support)")
ax[1].set_ylabel("Churn rate")
plt.tight_layout()
save(fig, "eda_tenure_contract_protection.png")
plt.show()

print(df.groupby("TenureGroup", observed=True)["ChurnFlag"].mean().round(3))
print(internet.groupby("NumProtection")["ChurnFlag"].agg(["mean", "size"]).round(3))

fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(df[num_cols + ["ChurnFlag"]].corr(), annot=True, fmt=".2f", cmap="coolwarm",
            vmin=-1, vmax=1, ax=ax)
ax.set_title("Correlation of numeric attributes")
save(fig, "eda_numeric_correlation.png")
plt.show()

encoded = pd.get_dummies(df.drop(columns=["customerID", "Churn", "TenureGroup"]), drop_first=False, dtype=int)
corr_with_churn = encoded.corr()["ChurnFlag"].drop("ChurnFlag").sort_values()
fig, ax = plt.subplots(figsize=(8, 12))
corr_with_churn.plot(kind="barh", ax=ax,
                     color=["#fc8d62" if v > 0 else "#66c2a5" for v in corr_with_churn])
ax.set_title("Correlation of each (one-hot encoded) attribute with churn")
save(fig, "eda_correlation_with_churn.png")
plt.show()
pd.concat([corr_with_churn.head(6), corr_with_churn.tail(6)]).round(3)
```

## A.4 notebooks/02_preprocessing.ipynb

```python
import sys
sys.path.append("..")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.preprocessing import (
    load_raw, clean, add_features, split_data, save_splits, build_preprocessor,
    get_feature_names, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET, FIGURES_DIR,
)

sns.set_theme(style="whitegrid", palette="Set2")
raw = load_raw()
print("Raw shape:", raw.shape)

print("Duplicate customer IDs:", raw["customerID"].duplicated().sum())
print("Fully duplicated rows:", raw.duplicated().sum())
# customerID is unique for every row -> an identifier, not a feature. It is dropped in clean().

print(raw["TotalCharges"].dtype, "| blank strings:", (raw["TotalCharges"].str.strip() == "").sum())
print(raw["OnlineSecurity"].value_counts())

df = clean(raw)
print("Clean shape:", df.shape)
print("Missing values after cleaning:", df.isna().sum().sum())
print(df.dtypes.value_counts())
print("\nOnlineSecurity after merging labels:\n", df["OnlineSecurity"].value_counts())
print("\nTarget encoding:\n", df[TARGET].value_counts())

# Validation: rules the cleaned data must follow
assert df["TotalCharges"].notna().all()
assert (df["TotalCharges"] >= 0).all() and (df["MonthlyCharges"] > 0).all()
assert df["tenure"].between(0, 72).all()
assert set(df[TARGET].unique()) == {0, 1}
# TotalCharges should be roughly tenure x MonthlyCharges
approx = df["tenure"] * df["MonthlyCharges"]
print("Median |TotalCharges - tenure*MonthlyCharges| / TotalCharges:",
      ((df["TotalCharges"] - approx).abs() / df["TotalCharges"].clip(lower=1)).median().round(3))
print("All validation checks passed")

df = add_features(df)
print(df.groupby("NumProtectionServices")[TARGET].agg(["mean", "size"]).round(3))

X_train, X_test, y_train, y_test = split_data(df)
print("Train:", X_train.shape, "churn rate", round(y_train.mean(), 4))
print("Test: ", X_test.shape, "churn rate", round(y_test.mean(), 4))
save_splits(X_train, X_test, y_train, y_test)
print("Saved data/processed/train.csv and test.csv")

pre = build_preprocessor()
X_train_t = pre.fit_transform(X_train)
feature_names = get_feature_names(pre)
print("Features after encoding:", len(feature_names))
pd.DataFrame(X_train_t, columns=feature_names).head()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
X_train[NUMERIC_FEATURES].boxplot(ax=axes[0])
axes[0].set_title("Numeric features before scaling")
pd.DataFrame(X_train_t[:, :len(NUMERIC_FEATURES)], columns=NUMERIC_FEATURES).boxplot(ax=axes[1])
axes[1].set_title("After z-score standardisation")
plt.tight_layout()
fig.savefig(FIGURES_DIR / "prep_scaling_effect.png", dpi=150, bbox_inches="tight")
plt.show()
```

## A.5 notebooks/03_knn.ipynb

```python
import sys
sys.path.append("..")

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.neighbors import KNeighborsClassifier

from src.preprocessing import (load_splits, build_preprocessor, build_scaler, build_encoder,
                               CATEGORICAL_FEATURES, MODELS_DIR, RANDOM_STATE)
from src.evaluation import (CV, SCORING, PRIMARY_METRIC, evaluate, print_report, plot_confusion,
                            cv_results_table, save_fig, save_metrics, save_params)

sns.set_theme(style="whitegrid")
X_train, X_test, y_train, y_test = load_splits()
print(X_train.shape, X_test.shape)

baseline = Pipeline([
    ("prep", build_preprocessor()),
    ("model", KNeighborsClassifier()),          # k=5, uniform, Euclidean (Minkowski p=2)
])
cv_base = cross_validate(baseline, X_train, y_train, cv=CV, scoring=SCORING)
print("Baseline 5-fold CV (train set):")
print({k.replace("test_", ""): round(v.mean(), 4) for k, v in cv_base.items() if k.startswith("test_")})

baseline.fit(X_train, y_train)
print_report(baseline, X_test, y_test)

pipe = Pipeline([
    ("scale", build_scaler()),        # scale numerics, categories stay as text
    ("smote", "passthrough"),         # SMOTENC on mixed data (training folds only)
    ("encode", build_encoder()),      # one-hot encode after oversampling
    ("model", KNeighborsClassifier()),
])
param_grid = {
    "smote": ["passthrough", SMOTENC(categorical_features=CATEGORICAL_FEATURES,
                                     random_state=RANDOM_STATE)],
    "model__n_neighbors": list(range(1, 52, 2)),
    "model__weights": ["uniform", "distance"],
    "model__metric": ["euclidean", "manhattan"],
}
search = GridSearchCV(pipe, param_grid, cv=CV, scoring=SCORING, refit=PRIMARY_METRIC,
                      n_jobs=-1, return_train_score=True)
search.fit(X_train, y_train)
print("Combinations tried:", len(search.cv_results_["params"]))
print("Best params:", search.best_params_)
print("Best CV F1:", round(search.best_score_, 4))

cv_results_table(search, top=10)

# Effect of k (validation curve) with the other best settings fixed
res = pd.DataFrame(search.cv_results_)
best = search.best_params_
mask = ((res["param_model__weights"] == best["model__weights"]) &
        (res["param_model__metric"] == best["model__metric"]) &
        (res["param_smote"].astype(str) == str(best["smote"])))
curve = res[mask].sort_values("param_model__n_neighbors")
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(curve["param_model__n_neighbors"], curve["mean_train_f1"], marker="o", label="Train F1")
ax.plot(curve["param_model__n_neighbors"], curve["mean_test_f1"], marker="o", label="CV F1")
ax.axvline(best["model__n_neighbors"], ls="--", c="grey", label=f"best k = {best['model__n_neighbors']}")
ax.set_xlabel("k (number of neighbours)")
ax.set_ylabel("F1 (churn)")
ax.set_title("KNN: effect of k on train and validation F1")
ax.legend()
save_fig(fig, "knn_k_curve.png")
plt.show()

# Effect of SMOTENC: best CV F1 / recall with and without oversampling
res["smote_on"] = res["param_smote"].astype(str) != "passthrough"
res.groupby("smote_on")[["mean_test_f1", "mean_test_recall", "mean_test_precision"]].max().round(4)

tuned = search.best_estimator_
print_report(tuned, X_test, y_test)

rows = [
    {**evaluate(baseline, X_train, y_train, "KNN baseline"), "set": "train"},
    {**evaluate(baseline, X_test, y_test, "KNN baseline"), "set": "test"},
    {**evaluate(tuned, X_train, y_train, "KNN tuned"), "set": "train"},
    {**evaluate(tuned, X_test, y_test, "KNN tuned"), "set": "test"},
]
metrics = save_metrics(rows, "knn_results.csv")
metrics.round(4)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plot_confusion(baseline, X_test, y_test, "KNN baseline", ax=axes[0])
plot_confusion(tuned, X_test, y_test, "KNN tuned", ax=axes[1])
plt.tight_layout()
save_fig(fig, "knn_confusion_matrices.png")
plt.show()

# store the oversampler by name only (e.g. "SMOTENC") so the JSON stays readable
params = {k: (type(v).__name__ if k == "smote" and v != "passthrough" else v)
          for k, v in search.best_params_.items()}
save_params(params, "knn_best_params.json")
MODELS_DIR.mkdir(exist_ok=True)
joblib.dump({"baseline": baseline, "tuned": tuned}, MODELS_DIR / "knn.joblib")
print("Saved models/knn.joblib")
```

## A.6 notebooks/04_logistic_regression.ipynb

```python
import sys
sys.path.append("..")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline

from src.preprocessing import load_splits, build_preprocessor, get_feature_names, MODELS_DIR, RANDOM_STATE
from src.evaluation import (CV, SCORING, PRIMARY_METRIC, evaluate, print_report, plot_confusion,
                            cv_results_table, save_fig, save_metrics, save_params)

sns.set_theme(style="whitegrid")
X_train, X_test, y_train, y_test = load_splits()

baseline = Pipeline([
    ("prep", build_preprocessor()),
    ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
])
cv_base = cross_validate(baseline, X_train, y_train, cv=CV, scoring=SCORING)
print("Baseline 5-fold CV (train set):")
print({k.replace("test_", ""): round(v.mean(), 4) for k, v in cv_base.items() if k.startswith("test_")})
baseline.fit(X_train, y_train)
print_report(baseline, X_test, y_test)

import warnings
from sklearn.exceptions import UndefinedMetricWarning
# Very strong L1 regularisation (C=0.001) shrinks every weight to zero, so the model predicts
# no churners at all and precision is undefined. That is an expected result of the grid, not an error.
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

pipe = Pipeline([
    ("prep", build_preprocessor()),
    ("model", LogisticRegression(solver="liblinear", max_iter=2000, random_state=RANDOM_STATE)),
])
param_grid = {
    "model__C": [0.001, 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 100],
    "model__penalty": ["l1", "l2"],
    "model__class_weight": [None, "balanced"],
}
search = GridSearchCV(pipe, param_grid, cv=CV, scoring=SCORING, refit=PRIMARY_METRIC,
                      n_jobs=-1, return_train_score=True)
search.fit(X_train, y_train)
print("Combinations tried:", len(search.cv_results_["params"]))
print("Best params:", search.best_params_)
print("Best CV F1:", round(search.best_score_, 4))

cv_results_table(search, top=10)

# Effect of C and class weighting on CV F1 (best penalty for each point)
res = pd.DataFrame(search.cv_results_)
res["class_weight"] = res["param_model__class_weight"].astype(str)
res["penalty"] = res["param_model__penalty"]
fig, ax = plt.subplots(figsize=(8, 4))
sns.lineplot(data=res, x="param_model__C", y="mean_test_f1", hue="class_weight", style="penalty",
             markers=True, ax=ax)
ax.set_xscale("log")
ax.set_xlabel("C (log scale)")
ax.set_ylabel("CV F1 (churn)")
ax.set_title("Logistic Regression: effect of C, penalty and class weight")
save_fig(fig, "lr_tuning_curve.png")
plt.show()

tuned = search.best_estimator_
print_report(tuned, X_test, y_test)
rows = [
    {**evaluate(baseline, X_train, y_train, "Logistic Regression baseline"), "set": "train"},
    {**evaluate(baseline, X_test, y_test, "Logistic Regression baseline"), "set": "test"},
    {**evaluate(tuned, X_train, y_train, "Logistic Regression tuned"), "set": "train"},
    {**evaluate(tuned, X_test, y_test, "Logistic Regression tuned"), "set": "test"},
]
metrics = save_metrics(rows, "logistic_regression_results.csv")
metrics.round(4)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plot_confusion(baseline, X_test, y_test, "Logistic Regression baseline", ax=axes[0])
plot_confusion(tuned, X_test, y_test, "Logistic Regression tuned", ax=axes[1])
plt.tight_layout()
save_fig(fig, "lr_confusion_matrices.png")
plt.show()

names = get_feature_names(tuned.named_steps["prep"])
coefs = pd.Series(tuned.named_steps["model"].coef_[0], index=names).sort_values()
fig, ax = plt.subplots(figsize=(8, 9))
coefs.plot(kind="barh", ax=ax, color=["#66c2a5" if c < 0 else "#fc8d62" for c in coefs])
ax.set_title("Tuned Logistic Regression coefficients (log-odds of churn)")
save_fig(fig, "lr_coefficients.png")
plt.show()
pd.DataFrame({"coef": coefs, "odds_ratio": np.exp(coefs)}).round(3).sort_values("coef", ascending=False)

save_params(search.best_params_, "logistic_regression_best_params.json")
MODELS_DIR.mkdir(exist_ok=True)
joblib.dump({"baseline": baseline, "tuned": tuned}, MODELS_DIR / "logistic_regression.joblib")
print("Saved models/logistic_regression.joblib")
```

## A.7 notebooks/05_random_forest.ipynb

```python
import sys
sys.path.append("..")

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline

from src.preprocessing import load_splits, build_preprocessor, get_feature_names, MODELS_DIR, RANDOM_STATE
from src.evaluation import (CV, SCORING, PRIMARY_METRIC, evaluate, print_report, plot_confusion,
                            cv_results_table, save_fig, save_metrics, save_params)

sns.set_theme(style="whitegrid")
X_train, X_test, y_train, y_test = load_splits()

baseline = Pipeline([
    ("prep", build_preprocessor()),
    ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
])
cv_base = cross_validate(baseline, X_train, y_train, cv=CV, scoring=SCORING)
print("Baseline 5-fold CV (train set):")
print({k.replace("test_", ""): round(v.mean(), 4) for k, v in cv_base.items() if k.startswith("test_")})
baseline.fit(X_train, y_train)
print_report(baseline, X_test, y_test)
print("Train F1 vs test F1:", round(evaluate(baseline, X_train, y_train, "")["f1"], 3),
      round(evaluate(baseline, X_test, y_test, "")["f1"], 3), "-> fully grown trees overfit")

pipe = Pipeline([
    ("prep", build_preprocessor()),
    ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
])
param_grid = {
    "model__n_estimators": [100, 300, 500],
    "model__max_depth": [None, 6, 10, 14],
    "model__min_samples_leaf": [1, 5, 10],
    "model__max_features": ["sqrt", "log2"],
    "model__class_weight": [None, "balanced_subsample"],
}
search = GridSearchCV(pipe, param_grid, cv=CV, scoring=SCORING, refit=PRIMARY_METRIC,
                      n_jobs=-1, return_train_score=True)
search.fit(X_train, y_train)
print("Combinations tried:", len(search.cv_results_["params"]))
print("Best params:", search.best_params_)
print("Best CV F1:", round(search.best_score_, 4))

cv_results_table(search, top=10)

# Effect of max_depth on train vs validation F1 (overfitting check), best other settings
res = pd.DataFrame(search.cv_results_)
best = search.best_params_
mask = ((res["param_model__n_estimators"] == best["model__n_estimators"]) &
        (res["param_model__min_samples_leaf"] == best["model__min_samples_leaf"]) &
        (res["param_model__max_features"] == best["model__max_features"]) &
        (res["param_model__class_weight"].astype(str) == str(best["model__class_weight"])))
curve = res[mask].copy()
curve["depth"] = ["None (full)" if (v is None or v != v) else str(int(v))
                  for v in curve["param_model__max_depth"]]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(curve["depth"], curve["mean_train_f1"], marker="o", label="Train F1")
ax.plot(curve["depth"], curve["mean_test_f1"], marker="o", label="CV F1")
ax.set_xlabel("max_depth")
ax.set_ylabel("F1 (churn)")
ax.set_title("Random Forest: effect of tree depth")
ax.legend()
save_fig(fig, "rf_depth_curve.png")
plt.show()

tuned = search.best_estimator_
print_report(tuned, X_test, y_test)
rows = [
    {**evaluate(baseline, X_train, y_train, "Random Forest baseline"), "set": "train"},
    {**evaluate(baseline, X_test, y_test, "Random Forest baseline"), "set": "test"},
    {**evaluate(tuned, X_train, y_train, "Random Forest tuned"), "set": "train"},
    {**evaluate(tuned, X_test, y_test, "Random Forest tuned"), "set": "test"},
]
metrics = save_metrics(rows, "random_forest_results.csv")
metrics.round(4)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plot_confusion(baseline, X_test, y_test, "Random Forest baseline", ax=axes[0])
plot_confusion(tuned, X_test, y_test, "Random Forest tuned", ax=axes[1])
plt.tight_layout()
save_fig(fig, "rf_confusion_matrices.png")
plt.show()

names = get_feature_names(tuned.named_steps["prep"])
imp = pd.Series(tuned.named_steps["model"].feature_importances_, index=names).sort_values()
fig, ax = plt.subplots(figsize=(8, 9))
imp.plot(kind="barh", ax=ax, color="#8da0cb")
ax.set_title("Tuned Random Forest feature importance")
save_fig(fig, "rf_feature_importance.png")
plt.show()
imp.sort_values(ascending=False).head(10).round(4)

save_params(search.best_params_, "random_forest_best_params.json")
MODELS_DIR.mkdir(exist_ok=True)
joblib.dump({"baseline": baseline, "tuned": tuned}, MODELS_DIR / "random_forest.joblib")
print("Saved models/random_forest.joblib")
```

## A.8 notebooks/06_model_comparison.ipynb

```python
import sys
sys.path.append("..")

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, average_precision_score

from src.preprocessing import load_splits, MODELS_DIR, METRICS_DIR
from src.evaluation import evaluate, plot_confusion, plot_roc, save_fig, save_metrics

sns.set_theme(style="whitegrid")
X_train, X_test, y_train, y_test = load_splits()

models = {}
for key, label in [("knn", "KNN"), ("logistic_regression", "Logistic Regression"),
                   ("random_forest", "Random Forest")]:
    saved = joblib.load(MODELS_DIR / f"{key}.joblib")
    models[f"{label} baseline"] = saved["baseline"]
    models[f"{label} tuned"] = saved["tuned"]
list(models)

rows = [evaluate(m, X_test, y_test, name) for name, m in models.items()]
results = save_metrics(rows, "model_comparison_test.csv").set_index("model")
results.round(3).style.highlight_max(axis=0, color="#c7e9c0")

long = results.reset_index().melt(id_vars="model", var_name="metric", value_name="score")
long["setting"] = long["model"].str.split().str[-1]
long["algorithm"] = long["model"].str.rsplit(n=1).str[0]
g = sns.catplot(data=long, x="metric", y="score", hue="algorithm", col="setting", kind="bar",
                height=4, aspect=1.4, palette="Set2")
g.set_titles("{col_name} models")
g.set(ylim=(0, 1))
g.figure.suptitle("Test-set performance: baseline vs tuned", y=1.04)
save_fig(g.figure, "comparison_metrics_bar.png")
plt.show()

from sklearn.model_selection import cross_validate
from src.evaluation import CV
cv_rows = []
for name, m in models.items():
    cv = cross_validate(m, X_train, y_train, cv=CV, scoring=["f1", "roc_auc"], n_jobs=-1)
    cv_rows.append({"model": name,
                    "cv_f1_mean": cv["test_f1"].mean(), "cv_f1_std": cv["test_f1"].std(),
                    "cv_roc_auc_mean": cv["test_roc_auc"].mean(), "cv_roc_auc_std": cv["test_roc_auc"].std()})
cv_table = save_metrics(cv_rows, "model_comparison_cv.csv").set_index("model")
cv_table.round(3)

fit_rows = []
for name, m in models.items():
    fit_rows.append({"model": name,
                     "train_f1": evaluate(m, X_train, y_train, name)["f1"],
                     "test_f1": evaluate(m, X_test, y_test, name)["f1"]})
fit = pd.DataFrame(fit_rows).set_index("model")
fit["gap"] = fit["train_f1"] - fit["test_f1"]
save_metrics(fit.reset_index().to_dict("records"), "model_comparison_overfitting.csv")
fit.round(3)

tuned = {k: v for k, v in models.items() if k.endswith("tuned")}
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, m) in zip(axes, tuned.items()):
    plot_confusion(m, X_test, y_test, name, ax=ax)
plt.tight_layout()
save_fig(fig, "comparison_confusion_matrices.png")
plt.show()

plot_roc(tuned, X_test, y_test, title="ROC curves – tuned models", filename="comparison_roc.png")
plt.show()

fig, ax = plt.subplots(figsize=(6, 5))
for name, m in tuned.items():
    prob = m.predict_proba(X_test)[:, 1]
    p, r, _ = precision_recall_curve(y_test, prob)
    ax.plot(r, p, label=f"{name} (AP = {average_precision_score(y_test, prob):.3f})")
ax.axhline(y_test.mean(), ls="--", c="grey", label=f"No-skill ({y_test.mean():.3f})")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision–recall curves – tuned models")
ax.legend()
save_fig(fig, "comparison_pr_curve.png")
plt.show()

import json
params = {}
for key, label in [("knn", "KNN"), ("logistic_regression", "Logistic Regression"),
                   ("random_forest", "Random Forest")]:
    with open(METRICS_DIR / f"{key}_best_params.json") as f:
        params[label] = json.load(f)
pd.DataFrame({k: pd.Series(v) for k, v in params.items()}).fillna("–")

from sklearn.metrics import confusion_matrix
best = models["Random Forest tuned"]
pred = pd.Series(best.predict(X_test), index=X_test.index)
fair_rows = []
for attr in ["gender", "SeniorCitizen"]:
    for grp, idx in X_test.groupby(attr).groups.items():
        tn, fp, fn, tp = confusion_matrix(y_test[idx], pred[idx], labels=[0, 1]).ravel()
        fair_rows.append({"attribute": attr, "group": grp, "customers": len(idx),
                          "actual churn rate": y_test[idx].mean(),
                          "predicted churn rate": pred[idx].mean(),
                          "recall": tp / (tp + fn), "false positive rate": fp / (fp + tn)})
fair = save_metrics(fair_rows, "fairness_check_rf_tuned.csv")
fair.round(3)
```
