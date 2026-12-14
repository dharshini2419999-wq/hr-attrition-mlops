"""Evidence for each engineered feature: does the data back the hypothesis, and does it help validation?"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.features import ENGINEERED_INPUTS, NUMERIC, ORDINAL, HRFeatures, labels

MATERIAL_GAP = 0.02
MATERIAL_AP_GAIN = 0.001

# expected = direction in which a larger feature value should move attrition risk
HYPOTHESES = {
    "promotion_stagnation": {
        "hypothesis": "Many years per promotion signals blocked progression and raises attrition.",
        "expected": "higher_risk_when_high",
    },
    "income_per_level": {
        "hypothesis": "Low monthly income for the job level signals pay dissatisfaction and raises attrition.",
        "expected": "higher_risk_when_low",
    },
    "overtime_low_satisfaction": {
        "hypothesis": "Overtime combined with low or medium satisfaction signals strain and raises attrition.",
        "expected": "higher_risk_when_high",
    },
    "early_tenure": {
        "hypothesis": "Two years or less at the company signals onboarding friction and raises attrition.",
        "expected": "higher_risk_when_high",
    },
    "pay_vs_peer_median": {
        "hypothesis": "Pay below the median for the same role and level signals unfair pay and raises attrition.",
        "expected": "higher_risk_when_low",
    },
}


def ablation_verdict(with_feature_scores, without_feature_scores):
    """Paired per-fold comparison. 'Improves' needs a material mean gain and a win in every fold;
    a win in every fold with a smaller gain is reported separately as small but consistent."""
    deltas = np.asarray(with_feature_scores, dtype=float) - np.asarray(without_feature_scores, dtype=float)
    wins_every_fold = bool((deltas > 0).all())
    if wins_every_fold and deltas.mean() >= MATERIAL_AP_GAIN:
        verdict = "improves validation AP"
    elif wins_every_fold:
        verdict = "small but consistent gain (below materiality threshold)"
    else:
        verdict = "no reliable improvement"
    return {
        "fold_delta_ap": [float(d) for d in deltas],
        "mean_delta_ap": float(deltas.mean()),
        "std_delta_ap": float(deltas.std(ddof=1)) if len(deltas) > 1 else 0.0,
        "verdict": verdict,
    }


def _input_codes(frame, column):
    if column in NUMERIC:
        return pd.to_numeric(frame[column], errors="coerce")
    if column in ORDINAL:
        return frame[column].map({level: i for i, level in enumerate(ORDINAL[column])}).astype(float)
    return None


def hypothesis_report(train):
    """Univariate, descriptive check on training rows only; it never feeds the model."""
    y = labels(train)
    features = HRFeatures().fit(train).transform(train)
    report = {}
    for name, spec in HYPOTHESES.items():
        values = features[name]
        if set(values.dropna().unique()) <= {0.0, 1.0}:
            rates = y.groupby(values).mean()
            low, high = float(rates.get(0.0, np.nan)), float(rates.get(1.0, np.nan))
            bands = {"0": low, "1": high, "share_with_flag": float(values.mean())}
        else:
            quartile = pd.qcut(values.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
            rates = y.groupby(quartile, observed=True).mean()
            low, high = float(rates["Q1"]), float(rates["Q4"])
            bands = {band: float(rate) for band, rate in rates.items()}
        gap = high - low
        toward_risk = gap if spec["expected"] == "higher_risk_when_high" else -gap
        outcome = "supported" if toward_risk >= MATERIAL_GAP else "opposite" if toward_risk <= -MATERIAL_GAP else "inconclusive"
        correlations = {}
        for column in ENGINEERED_INPUTS[name]:
            codes = _input_codes(train, column)
            if codes is not None:
                correlations[column] = float(values.corr(codes, method="spearman"))
        report[name] = {
            "hypothesis": spec["hypothesis"],
            "expected_direction": spec["expected"],
            "attrition_rate_by_band": bands,
            "high_minus_low_gap": float(gap),
            "data_check": outcome,
            "univariate_roc_auc": float(roc_auc_score(y, values.fillna(values.median()))),
            "spearman_with_inputs": correlations,
        }
    return report
