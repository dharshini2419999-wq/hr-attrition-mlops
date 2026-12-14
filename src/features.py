"""Input contract and fold-safe HR feature engineering."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.utils.validation import check_is_fitted

ID = "Employee ID"
TARGET = "Attrition"
NUMERIC = [
    "Age", "Years at Company", "Monthly Income", "Number of Promotions",
    "Distance from Home", "Number of Dependents", "Company Tenure",
]
ORDINAL = {
    "Work-Life Balance": ["Poor", "Fair", "Good", "Excellent"],
    "Job Satisfaction": ["Low", "Medium", "High", "Very High"],
    "Performance Rating": ["Low", "Below Average", "Average", "High"],
    "Education Level": [
        "High School", "Associate Degree", "Bachelor’s Degree", "Master’s Degree", "PhD",
    ],
    "Job Level": ["Entry", "Mid", "Senior"],
    "Company Size": ["Small", "Medium", "Large"],
    "Company Reputation": ["Poor", "Fair", "Good", "Excellent"],
    "Employee Recognition": ["Low", "Medium", "High", "Very High"],
}
NOMINAL = [
    "Gender", "Job Role", "Overtime", "Marital Status", "Remote Work",
    "Leadership Opportunities", "Innovation Opportunities",
]
INPUT_FEATURES = NUMERIC + list(ORDINAL) + NOMINAL
ENGINEERED = [
    "promotion_stagnation", "income_per_level", "overtime_low_satisfaction",
    "early_tenure", "pay_vs_peer_median",
]
ENGINEERED_INPUTS = {
    "promotion_stagnation": {"Years at Company", "Number of Promotions"},
    "income_per_level": {"Monthly Income", "Job Level"},
    "overtime_low_satisfaction": {"Overtime", "Job Satisfaction"},
    "early_tenure": {"Years at Company"},
    "pay_vs_peer_median": {"Monthly Income", "Job Role", "Job Level"},
}
MIN_PEERS = 30


def resolve_engineered(excluded=()):
    """Engineered features that remain usable once the excluded inputs are removed."""
    unknown = set(excluded) - set(INPUT_FEATURES)
    if unknown:
        raise ValueError(f"Unknown features to exclude: {sorted(unknown)}")
    return tuple(name for name in ENGINEERED if not ENGINEERED_INPUTS[name] & set(excluded))


def validate_frame(frame, require_target=False):
    required = [ID] + INPUT_FEATURES + ([TARGET] if require_target else [])
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Input contains no rows")
    if frame[ID].isna().any() or frame[ID].duplicated().any():
        raise ValueError("Employee ID must be non-null and unique within each batch")
    for column in NUMERIC:
        parsed = pd.to_numeric(frame[column], errors="coerce")
        if (frame[column].notna() & parsed.isna()).any() or np.isinf(parsed).any():
            raise ValueError(f"{column} contains non-numeric or infinite values")
        if (parsed < 0).any() or (column == "Age" and (parsed == 0).any()):
            raise ValueError(f"{column} contains invalid negative values or a zero age")
    for column, levels in ORDINAL.items():
        unknown = set(frame[column].dropna().unique()) - set(levels)
        if unknown:
            raise ValueError(f"{column} contains unknown levels {sorted(map(str, unknown))}; expected {levels}")
    if require_target and (frame[TARGET].isna().any() or not frame[TARGET].isin(["Left", "Stayed"]).all()):
        raise ValueError("Attrition must contain only non-null Left or Stayed labels")


def labels(frame):
    return (frame[TARGET] == "Left").astype(int)


class HRFeatures(BaseEstimator, TransformerMixin):
    """Row-wise interactions plus peer pay medians learned only from the rows passed to fit."""

    def __init__(self, features=tuple(ENGINEERED)):
        self.features = features

    def fit(self, X, y=None):
        unknown = set(self.features) - set(ENGINEERED)
        if unknown:
            raise ValueError(f"Unknown engineered features: {sorted(unknown)}")
        self.feature_names_in_ = np.asarray(INPUT_FEATURES, dtype=object)
        self.peer_medians_ = {}
        self.overall_median_ = np.nan
        if "pay_vs_peer_median" in self.features:
            peers = pd.DataFrame({
                "role": X["Job Role"], "level": X["Job Level"],
                "income": pd.to_numeric(X["Monthly Income"], errors="raise"),
            })
            self.overall_median_ = float(peers["income"].median())
            summary = peers.dropna().groupby(["role", "level"])["income"].agg(["median", "size"])
            self.peer_medians_ = {key: float(row["median"]) for key, row in summary.iterrows()
                                  if row["size"] >= MIN_PEERS}
        return self

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")
        result = X.loc[:, INPUT_FEATURES].copy()
        for col in NUMERIC:
            result[col] = pd.to_numeric(result[col], errors="raise")
        years = result["Years at Company"]
        if "promotion_stagnation" in self.features:
            result["promotion_stagnation"] = years / (result["Number of Promotions"] + 1)
        if "income_per_level" in self.features:
            level = result["Job Level"].map({"Entry": 1, "Mid": 2, "Senior": 3})
            result["income_per_level"] = result["Monthly Income"] / level
        if "overtime_low_satisfaction" in self.features:
            risk = ((result["Overtime"] == "Yes") & result["Job Satisfaction"].isin(["Low", "Medium"]))
            risk = risk.astype(float).mask(result["Overtime"].isna() | result["Job Satisfaction"].isna())
            result["overtime_low_satisfaction"] = risk
        if "early_tenure" in self.features:
            result["early_tenure"] = (years <= 2).astype(float).mask(years.isna())
        if "pay_vs_peer_median" in self.features:
            peer = pd.Series(
                [self.peer_medians_.get(key, self.overall_median_)
                 for key in zip(result["Job Role"], result["Job Level"])],
                index=result.index,
            )
            result["pay_vs_peer_median"] = result["Monthly Income"] / peer.where(peer > 0)
        return result


def unseen_nominal_values(pipeline, frame):
    """Nominal values absent from the training data; they are encoded as all zeros."""
    preprocessor = pipeline.named_steps["preprocess"]
    unseen = {}
    for name, _, columns in preprocessor.transformers_:
        if name != "nominal":
            continue
        encoder = preprocessor.named_transformers_["nominal"].named_steps["encode"]
        for column, categories in zip(columns, encoder.categories_):
            new = set(frame[column].dropna().unique()) - set(categories)
            if new:
                unseen[column] = sorted(map(str, new))
    return unseen


def make_preprocessor(engineered, excluded=()):
    excluded = set(excluded)
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True))])
    ordinal = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encode", OrdinalEncoder(
            categories=[levels for name, levels in ORDINAL.items() if name not in excluded],
            handle_unknown="use_encoded_value", unknown_value=-1,
        )),
    ])
    nominal = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    groups = [
        ("numeric", numeric, [c for c in NUMERIC if c not in excluded] + list(engineered)),
        ("ordinal", ordinal, [c for c in ORDINAL if c not in excluded]),
        ("nominal", nominal, [c for c in NOMINAL if c not in excluded]),
    ]
    return ColumnTransformer([group for group in groups if group[2]], verbose_feature_names_out=False)


def make_pipeline(model, engineered=None, excluded=()):
    """Excluded inputs stay in the CSV contract but never reach the model."""
    if engineered is None:
        engineered = resolve_engineered(excluded)
    return Pipeline([
        ("features", HRFeatures(features=tuple(engineered))),
        ("preprocess", make_preprocessor(engineered, excluded)),
        ("model", model),
    ])
