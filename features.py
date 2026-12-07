"""Engineered features and the shared sklearn preprocessing pipeline."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

import config

# Flags mined from free-text seller descriptions.
DESCRIPTION_PATTERNS = {
    "desc_one_owner": r"\b(?:one|1|single)[\s-]owner\b",
    "desc_clean_history": r"clean (?:carfax|autocheck|history|title)|no accidents|accident[\s-]free",
    "desc_certified": r"\bcertified\b|\bcpo\b",
    "desc_warranty": r"warrant(?:y|ies)",
    "desc_new_tires": r"new tires",
}

NUMERIC = ["age", "mileage", "miles_per_year", "mpg", "msrp", "has_accident", "one_owner",
           "certified", "clean_title", "personal_use", *DESCRIPTION_PATTERNS]
LOW_CARDINALITY = ["make", "model", "drivetrain", "fuel_type", "transmission", "exterior_color", "interior_color",
                   "seller_state"]
HIGH_CARDINALITY = ["model_trim", "seller"]
FEATURES = NUMERIC + LOW_CARDINALITY + HIGH_CARDINALITY
TARGET = "retention"


def add_features(df):
    df = df.copy()
    scraped_year = pd.to_datetime(df["scraped_at"], utc=True, format="ISO8601").dt.year
    df["age"] = (scraped_year - df["year"]).clip(lower=0)
    df["miles_per_year"] = df["mileage"] / df["age"].clip(lower=1)
    text = df["description"].fillna("").str.lower()
    for name, pattern in DESCRIPTION_PATTERNS.items():
        df[name] = text.str.contains(pattern, regex=True).astype(int)
    # "LE" on a Camry and "LE" on a Corolla are different trims, so encode trim within model.
    df["model_trim"] = df["model"] + " " + df["trim"].fillna("unknown").str.upper()
    return df


def load_dataset():
    df = add_features(pd.read_csv(config.CLEAN_CSV))
    return df[FEATURES], df[TARGET], df


def make_preprocessor():
    """Scale numerics, one-hot low-cardinality categoricals, target-encode high-cardinality ones."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    one_hot = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False)),
    ])
    target = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("encode", TargetEncoder(target_type="continuous",
                                 cv=KFold(5, shuffle=True, random_state=config.RANDOM_STATE))),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", one_hot, LOW_CARDINALITY),
        ("te", target, HIGH_CARDINALITY),
    ])
