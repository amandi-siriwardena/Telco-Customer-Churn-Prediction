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
