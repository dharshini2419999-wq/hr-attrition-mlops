"""Export tree SHAP explanations and label-free population drift reports."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from sklearn.model_selection import train_test_split

from src.features import ENGINEERED, ID, INPUT_FEATURES, NUMERIC, TARGET, labels, validate_frame

WARNING_PSI = 0.10
CRITICAL_PSI = 0.25
SIGNIFICANCE = 0.01
EPSILON = 1e-6
LEVELS = ("ok", "warning", "critical")


def _psi(reference_counts, current_counts):
    ref = np.asarray(reference_counts, dtype=float)
    cur = np.asarray(current_counts, dtype=float)
    ref = (ref + EPSILON) / (ref.sum() + EPSILON * len(ref))
    cur = (cur + EPSILON) / (cur.sum() + EPSILON * len(cur))
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def _chi_square(ref_counts, cur_counts):
    """Chi-square test of homogeneity on a 2 x k table; returns (Cramer's V, p-value)."""
    table = np.vstack([ref_counts.to_numpy(), cur_counts.to_numpy()]).astype(float)
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] < 2:
        return 0.0, 1.0
    chi2, p_value, _, _ = stats.chi2_contingency(table)
    return float(np.sqrt(chi2 / table.sum())), float(p_value)


def population_drift(reference, current):
    """Compare raw inputs before labels arrive; bins are fitted on the reference only.

    Numeric features: KS test (distribution shift) plus PSI on reference deciles. Categorical and ordinal
    features: chi-square test of homogeneity (effect size Cramer's V) plus PSI over category shares.
    The alert is driven by PSI magnitude (warning >= 0.10, critical >= 0.25) but only when the test also
    finds the shift statistically significant, at a Bonferroni-corrected level of 0.01 / 22 features, so
    small noisy batches do not raise false alarms while large real shifts always do; p-values alone would
    flag trivial shifts in large batches.
    """
    validate_frame(reference)
    validate_frame(current)
    rows = []
    for column in INPUT_FEATURES:
        ref = reference[column]
        cur = current[column]
        if column in NUMERIC:
            ref = pd.to_numeric(ref, errors="raise")
            cur = pd.to_numeric(cur, errors="raise")
            nonmissing = ref.dropna()
            if nonmissing.empty:
                raise ValueError(f"Reference column {column} contains only missing values")
            edges = np.unique(np.quantile(nonmissing, np.linspace(0, 1, 11)))
            edges = np.concatenate(([-np.inf], edges[1:-1], [np.inf]))
            ref_bin = pd.cut(ref, edges, labels=False, include_lowest=True)
            cur_bin = pd.cut(cur, edges, labels=False, include_lowest=True)
            categories = list(range(len(edges) - 1)) + ["<missing>"]
            ref_bin = ref_bin.astype(object).where(ref.notna(), "<missing>")
            cur_bin = cur_bin.astype(object).where(cur.notna(), "<missing>")
        else:
            ref_bin = ref.astype("string").fillna("<missing>")
            cur_bin = cur.astype("string").fillna("<missing>")
            categories = sorted(set(ref_bin) | set(cur_bin))
        ref_counts = ref_bin.value_counts().reindex(categories, fill_value=0)
        cur_counts = cur_bin.value_counts().reindex(categories, fill_value=0)
        value = _psi(ref_counts, cur_counts)
        if column in NUMERIC:
            kept_ref, kept_cur = ref.dropna(), cur.dropna()
            if len(kept_cur) == 0:
                effect, p_value = 1.0, 0.0
            else:
                ks = stats.ks_2samp(kept_ref, kept_cur)
                effect, p_value = float(ks.statistic), float(ks.pvalue)
            test_name, effect_name = "KS + PSI", "ks_statistic"
        else:
            effect, p_value = _chi_square(ref_counts, cur_counts)
            test_name, effect_name = "chi-square + PSI", "cramers_v"
        psi_level = "critical" if value >= CRITICAL_PSI else "warning" if value >= WARNING_PSI else "ok"
        level = psi_level if p_value < SIGNIFICANCE / len(INPUT_FEATURES) else "ok"
        rows.append({
            "feature": column, "type": "numeric" if column in NUMERIC else "categorical_or_ordinal",
            "test": test_name, "effect_name": effect_name, "effect_size": effect, "p_value": p_value,
            "psi": value, "psi_level": psi_level, "alert": level,
        })
    return pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)


def drift_summary(report):
    """Batch-level status: the worst feature alert, with counts and the features behind any alert."""
    counts = report["alert"].value_counts().reindex(LEVELS, fill_value=0)
    worst = max(report["alert"], key=LEVELS.index)
    return {
        "status": worst,
        "counts": {level: int(counts[level]) for level in LEVELS},
        "critical_features": report.loc[report["alert"] == "critical", "feature"].tolist(),
        "warning_features": report.loc[report["alert"] == "warning", "feature"].tolist(),
    }


def _group_contributions(pipeline, values):
    preprocessor = pipeline.named_steps["preprocess"]
    columns = {name: list(cols) for name, _, cols in preprocessor.transformers_ if name != "remainder"}
    groups = columns.get("numeric", []) + columns.get("ordinal", [])
    contributions = [values[:, index] for index in range(len(groups))]
    start = len(groups)
    nominal = columns.get("nominal", [])
    if nominal:
        encoder = preprocessor.named_transformers_["nominal"].named_steps["encode"]
        for name, categories in zip(nominal, encoder.categories_):
            end = start + len(categories)
            groups.append(name)
            contributions.append(values[:, start:end].sum(axis=1))
            start = end
    if start != values.shape[1]:
        raise ValueError("Unexpected transformed feature count; cannot aggregate SHAP values")
    return groups, np.column_stack(contributions)


def rank_importance(names, grouped):
    """Mean |SHAP| per original input, ranked; ties share the best rank."""
    importance = pd.DataFrame({"feature": names, "mean_abs_shap_log_odds": np.abs(grouped).mean(axis=0)})
    importance = importance.sort_values("mean_abs_shap_log_odds", ascending=False, ignore_index=True)
    importance.insert(0, "rank", importance["mean_abs_shap_log_odds"].rank(method="min", ascending=False).astype(int))
    importance["is_engineered"] = importance["feature"].isin(ENGINEERED)
    return importance


def explain(pipeline, test, threshold, output, sample_size):
    if len(test) <= sample_size:
        sample = test
    else:
        sample, _ = train_test_split(
            test, train_size=sample_size, random_state=42, stratify=labels(test),
        )
    transformed = pipeline.named_steps["features"].transform(sample)
    matrix = pipeline.named_steps["preprocess"].transform(transformed)
    booster = pipeline.named_steps["model"].get_booster()
    # Native XGBoost TreeSHAP returns one contribution per encoded feature plus bias.
    shap_values = booster.predict(xgb.DMatrix(matrix), pred_contribs=True)
    names, grouped = _group_contributions(pipeline, shap_values[:, :-1])
    importance = rank_importance(names, grouped)
    importance.to_csv(output / "global_shap.csv", index=False)
    importance.head(10).to_csv(output / "global_top10.csv", index=False)
    engineered = importance[importance["is_engineered"]]
    print("Engineered feature ranks:", dict(zip(engineered["feature"], engineered["rank"])), flush=True)
    probability = pipeline.predict_proba(test[INPUT_FEATURES])[:, 1]
    high_risk = np.flatnonzero(probability >= threshold)
    if len(high_risk) < 3:
        raise ValueError(f"Only {len(high_risk)} test rows meet threshold; three high-risk explanations are required")
    positions = high_risk[np.argsort(probability[high_risk])[-3:][::-1]]
    local = test.iloc[positions]
    local_features = pipeline.named_steps["features"].transform(local)
    local_matrix = pipeline.named_steps["preprocess"].transform(local_features)
    local_shap = booster.predict(xgb.DMatrix(local_matrix), pred_contribs=True)
    names, grouped = _group_contributions(pipeline, local_shap[:, :-1])
    records = []
    for row_index, (_, row) in enumerate(local.iterrows()):
        drivers = []
        for i in np.argsort(np.abs(grouped[row_index]))[-3:][::-1]:
            value = local_features.iloc[row_index][names[i]]
            if pd.isna(value):
                value = None
            elif isinstance(value, np.generic):
                value = value.item()
            contribution = float(grouped[row_index, i])
            drivers.append({"feature": names[i], "employee_value": value,
                            "shap_log_odds": contribution,
                            "risk_direction": "increases" if contribution > 0 else "decreases" if contribution < 0 else "neutral"})
        employee_id = row[ID]
        if isinstance(employee_id, np.generic):
            employee_id = employee_id.item()
        records.append({ID: employee_id, "attrition_probability": float(probability[positions[row_index]]),
                        "drivers": drivers})
    (output / "local_shap.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(sample)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="Reference training CSV")
    parser.add_argument("--test", required=True, help="Labeled holdout CSV")
    parser.add_argument("--model", default="artifacts/model.joblib")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--sample-size", type=int, default=3000,
                        help="Rows in the stratified test subsample used for global SHAP (2,000-5,000 is representative)")
    parser.add_argument("--batch", help="Optional unlabeled monthly employee CSV to check for drift against --train")
    args = parser.parse_args()
    if args.sample_size < 2:
        parser.error("sample-size must be at least 2")
    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    validate_frame(train, require_target=True)
    validate_frame(test, require_target=True)
    bundle = joblib.load(args.model)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    count = explain(bundle["pipeline"], test, bundle["threshold"], output, args.sample_size)
    baseline = population_drift(train, test)
    simulated = test.copy()
    simulated["Monthly Income"] = pd.to_numeric(simulated["Monthly Income"]) * 1.5
    simulated["Work-Life Balance"] = "Poor"
    shifted = population_drift(train, simulated)
    baseline.to_csv(output / "drift_baseline.csv", index=False)
    shifted.to_csv(output / "drift_simulated.csv", index=False)
    summaries = {"baseline_check": drift_summary(baseline), "simulated_check": drift_summary(shifted)}
    if args.batch:
        incoming = pd.read_csv(args.batch)
        batch_report = population_drift(train, incoming)
        batch_report.to_csv(output / "drift_batch.csv", index=False)
        summaries["incoming_batch"] = drift_summary(batch_report)
    (output / "drift_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"Explained {count} stratified test rows; saved SHAP and drift reports to {output}")
    for name, summary in summaries.items():
        print(f"{name}: {summary['status']} {summary['counts']} critical={summary['critical_features']}")


if __name__ == "__main__":
    main()
