"""Fit, compare, and persist leakage-free attrition classifiers."""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_val_score,
)
from sklearn.preprocessing import StandardScaler

from src.features import (
    ENGINEERED, ID, INPUT_FEATURES, labels, make_pipeline, resolve_engineered, validate_frame,
)
from src.feature_report import ablation_verdict, hypothesis_report
from src.model import BalancedXGBClassifier

LEAVER_VALUES = (1.0, 1 / 0.65, 2.0, 3.0, 5.0, 10.0)
SEED = 42


def wilson_lower_bound(rate, count, z):
    """One-sided lower confidence bound for a proportion (z = 1.645 for roughly 95%)."""
    count = np.asarray(count, dtype=float)
    rate = np.asarray(rate, dtype=float)
    centre = rate + z * z / (2 * count)
    margin = z * np.sqrt(rate * (1 - rate) / count + z * z / (4 * count * count))
    return (centre - margin) / (1 + z * z / count)


def select_threshold(y, probabilities, precision_floor, confidence_z=0.0):
    """Highest-recall threshold whose out-of-fold precision, less a safety margin, still meets the floor.

    With confidence_z > 0 the margin is a Wilson lower bound on precision, so a floor met only by luck in
    the training folds is not accepted; confidence_z = 0 uses the raw out-of-fold precision.
    """
    probabilities = np.asarray(probabilities)
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    flagged = len(probabilities) - np.searchsorted(np.sort(probabilities), thresholds, side="left")
    bound = wilson_lower_bound(precision[:-1], flagged, confidence_z) if confidence_z > 0 else precision[:-1]
    eligible = np.flatnonzero(bound >= precision_floor)
    if len(eligible):
        index = eligible[np.argmax(recall[eligible])]
        met_floor = True
    else:
        index = int(np.argmax(bound))
        met_floor = False
    return float(thresholds[index]), {
        "precision_floor": precision_floor,
        "floor_met": met_floor,
        "confidence_z": confidence_z,
        "oof_precision": float(precision[index]),
        "oof_precision_lower_bound": float(bound[index]),
        "oof_flagged": int(flagged[index]),
        "oof_recall": float(recall[index]),
    }


def paired_bootstrap_ci(y, probability_a, probability_b, resamples, seed):
    """95% interval for the average-precision gain of model B over model A on the same resampled rows."""
    y, a, b = np.asarray(y), np.asarray(probability_a), np.asarray(probability_b)
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(resamples):
        rows = rng.integers(0, len(y), len(y))
        if y[rows].min() == y[rows].max():
            continue
        gains.append(average_precision_score(y[rows], b[rows]) - average_precision_score(y[rows], a[rows]))
    gains = np.asarray(gains)
    low, high = np.percentile(gains, [2.5, 97.5])
    return {
        "resamples": int(len(gains)), "mean_gain": float(gains.mean()),
        "ci95_low": float(low), "ci95_high": float(high), "share_of_resamples_b_better": float(np.mean(gains > 0)),
    }


def metrics(y, probability, threshold):
    predicted = probability >= threshold
    return {
        "pr_auc_average_precision": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "threshold": threshold,
        "flagged_fraction": float(np.mean(predicted)),
    }


def threshold_cost_table(y_train, oof_probability, y_test, test_probability, chosen_threshold, values):
    """Net benefit of outreach per 1,000 employees, in units of one outreach conversation.

    Flagging someone costs 1 unit; reaching a true leaver is worth V units (retention success times the
    cost of a departure, in conversation units). Only the cost ratio matters, and counts are empirical,
    so no probability calibration is assumed. Marginal outreach pays off while precision >= 1 / V.
    """
    y_train, oof = np.asarray(y_train), np.asarray(oof_probability)
    y_test, test_probability = np.asarray(y_test), np.asarray(test_probability)
    precision, recall, thresholds = precision_recall_curve(y_train, oof)
    flagged = len(oof) - np.searchsorted(np.sort(oof), thresholds, side="left")
    true_positives = precision[:-1] * flagged

    def net_per_1000(value, tp, flagged_count, rows):
        return float((value * tp - flagged_count) / rows * 1000)

    chosen_oof = oof >= chosen_threshold
    chosen_test = test_probability >= chosen_threshold
    rows = []
    for value in values:
        best = int(np.argmax(value * true_positives - flagged))
        chosen_oof_net = net_per_1000(value, (chosen_oof & (y_train == 1)).sum(), chosen_oof.sum(), len(oof))
        best_net = net_per_1000(value, true_positives[best], flagged[best], len(oof))
        rows.append({
            "leaver_value_in_outreach_units": float(value),
            "breakeven_marginal_precision": float(1 / value),
            "cost_optimal_threshold_oof": float(thresholds[best]),
            "cost_optimal_flagged_share": float(flagged[best] / len(oof)),
            "cost_optimal_precision": float(precision[best]),
            "cost_optimal_recall": float(recall[best]),
            "net_benefit_per_1000_at_optimum_oof": best_net,
            "net_benefit_per_1000_at_chosen_threshold_oof": chosen_oof_net,
            "net_benefit_per_1000_at_chosen_threshold_test": net_per_1000(
                value, (chosen_test & (y_test == 1)).sum(), chosen_test.sum(), len(y_test),
            ),
            "chosen_threshold_share_of_optimal_net_benefit": float(chosen_oof_net / best_net) if best_net > 0 else None,
        })
    return rows


def evaluate_variant(estimator, X, y, X_test, y_test, cv, precision_floor, confidence_z=0.0):
    oof = cross_val_predict(estimator, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    threshold, selection = select_threshold(y, oof, precision_floor, confidence_z)
    fitted = clone(estimator).fit(X, y)
    return {
        "threshold_selection": selection,
        "test": metrics(y_test, fitted.predict_proba(X_test)[:, 1], threshold),
    }


def baseline_pipeline(engineered, excluded):
    pipeline = make_pipeline(LogisticRegression(class_weight="balanced", max_iter=1000), engineered, excluded)
    pipeline.steps.insert(-1, ("scale", StandardScaler()))
    return pipeline


def linear_feature_effects(X, y, cv, excluded):
    """Engineered features versus raw inputs for the linear baseline, which cannot learn ratios itself."""
    def scores(engineered):
        return cross_val_score(baseline_pipeline(engineered, excluded), X, y, cv=cv,
                               scoring="average_precision", n_jobs=1)

    active = resolve_engineered(excluded)
    raw = scores(())
    return {
        "folds": cv.get_n_splits(),
        "raw_inputs_only_cv_ap": float(np.mean(raw)),
        "all_engineered": ablation_verdict(scores(active), raw),
        "add_one_to_raw_inputs": {name: ablation_verdict(scores((name,)), raw) for name in active},
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--precision-floor", type=float, default=0.65)
    parser.add_argument("--floor-confidence-z", type=float, default=3.0,
                        help="One-sided z for the precision safety margin; 0 disables the margin")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Test-set bootstrap resamples")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--exclude-features", nargs="*", default=[], metavar="FEATURE",
                        help="Input columns kept in the CSV contract but hidden from the model, e.g. Gender")
    args = parser.parse_args()
    if args.trials < 1 or args.folds < 2 or args.threads < 1 or not 0 < args.precision_floor < 1:
        parser.error("trials/threads must be positive, folds >= 2, and precision floor between 0 and 1")
    if args.floor_confidence_z < 0 or args.bootstrap < 1:
        parser.error("floor-confidence-z must be non-negative and bootstrap must be positive")
    try:
        resolve_engineered(args.exclude_features)
    except ValueError as error:
        parser.error(str(error))
    return args


def main():
    args = parse_args()
    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    validate_frame(train, require_target=True)
    validate_frame(test, require_target=True)
    if set(train[ID]) & set(test[ID]):
        raise ValueError("Train and test share Employee IDs; holdout is not independent")
    X, y = train[INPUT_FEATURES], labels(train)
    X_test, y_test = test[INPUT_FEATURES], labels(test)
    if y.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("Both train and test must contain both attrition classes")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=SEED)

    excluded = tuple(dict.fromkeys(args.exclude_features))
    if excluded:
        dropped = sorted(set(ENGINEERED) - set(resolve_engineered(excluded)))
        print(f"Excluding inputs from the model: {list(excluded)}; dropped engineered features: {dropped}", flush=True)

    started = time.perf_counter()
    baseline = baseline_pipeline(None, excluded)
    print("Fitting logistic baseline and out-of-fold predictions...", flush=True)
    baseline_oof = cross_val_predict(baseline, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    baseline_threshold, baseline_selection = select_threshold(
        y, baseline_oof, args.precision_floor, args.floor_confidence_z,
    )
    baseline_cv_ap = float(np.mean(
        cross_val_score(baseline_pipeline(None, excluded), X, y, cv=cv, scoring="average_precision", n_jobs=1)
    ))
    baseline.fit(X, y)
    baseline_probability = baseline.predict_proba(X_test)[:, 1]
    baseline_test = metrics(y_test, baseline_probability, baseline_threshold)
    raw_baseline = evaluate_variant(
        baseline_pipeline((), excluded), X, y, X_test, y_test, cv, args.precision_floor, args.floor_confidence_z,
    )
    baseline_seconds = time.perf_counter() - started

    search_started = time.perf_counter()
    model = BalancedXGBClassifier(n_jobs=args.threads, random_state=SEED)
    pipeline = make_pipeline(model, excluded=excluded)
    space = {
        "model__n_estimators": [100, 160, 220],
        "model__max_depth": [2, 3, 4, 5],
        "model__learning_rate": [0.03, 0.06, 0.1],
        "model__min_child_weight": [1, 5, 15],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.8, 1.0],
        "model__reg_lambda": [1, 5, 10],
        "model__balance_classes": [False, True],
    }
    search = RandomizedSearchCV(
        pipeline, space, n_iter=args.trials, scoring="average_precision",
        cv=cv, random_state=SEED, n_jobs=1, refit=True, verbose=1, error_score="raise",
    )
    print("Searching boosted-tree hyperparameters...", flush=True)
    search.fit(X, y)
    search_seconds = time.perf_counter() - search_started
    best = search.best_estimator_
    print("Selecting threshold from out-of-fold training predictions...", flush=True)
    oof = cross_val_predict(clone(best), X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    threshold, selection = select_threshold(y, oof, args.precision_floor, args.floor_confidence_z)
    if not selection["floor_met"]:
        print("WARNING: precision floor not reached out of fold; using maximum-precision threshold.", flush=True)
    tuned_probability = best.predict_proba(X_test)[:, 1]
    tuned_test = metrics(y_test, tuned_probability, threshold)
    print("Bootstrapping the tuned-versus-baseline test gain...", flush=True)
    improvement = paired_bootstrap_ci(y_test, baseline_probability, tuned_probability, args.bootstrap, SEED)
    cost_analysis = {
        "definition": "Net benefit per 1,000 employees in outreach-conversation units: V x leavers reached - people flagged.",
        "tuned": threshold_cost_table(y, oof, y_test, tuned_probability, threshold, LEAVER_VALUES),
        "baseline": threshold_cost_table(y, baseline_oof, y_test, baseline_probability, baseline_threshold, LEAVER_VALUES),
    }

    print("Measuring individual feature ablations on training folds...", flush=True)
    all_scores = cross_val_score(clone(best), X, y, cv=cv, scoring="average_precision", n_jobs=1)
    all_cv = float(np.mean(all_scores))
    ablations = {}
    active = best.named_steps["features"].features
    for feature in active:
        retained = tuple(name for name in active if name != feature)
        candidate = make_pipeline(clone(best.named_steps["model"]), retained, excluded)
        scores = cross_val_score(candidate, X, y, cv=cv, scoring="average_precision", n_jobs=1)
        ablations[feature] = {
            "without_feature_cv_ap": float(np.mean(scores)),
            "delta_ap_with_feature": all_cv - float(np.mean(scores)),
            **ablation_verdict(all_scores, scores),
        }
    evidence = hypothesis_report(train)
    raw_only = cross_val_score(
        make_pipeline(clone(best.named_steps["model"]), (), excluded), X, y, cv=cv,
        scoring="average_precision", n_jobs=1,
    )
    group_effect = {"raw_inputs_only_cv_ap": float(np.mean(raw_only)), **ablation_verdict(all_scores, raw_only)}
    print("Evaluating engineered features on the linear baseline...", flush=True)
    linear_effects = {
        "primary_cv": linear_feature_effects(X, y, cv, excluded),
        "confirmation_cv": linear_feature_effects(
            X, y, StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 1), excluded,
        ),
    }
    feature_evaluation = {
        name: {**evidence[name], "ablation": ablations.get(name, "not used by this model")}
        for name in evidence
    }
    comparison = None
    if excluded:
        print("Comparing against a model that keeps the excluded inputs...", flush=True)
        comparison = evaluate_variant(
            make_pipeline(clone(best.named_steps["model"])), X, y, X_test, y_test, cv, args.precision_floor,
            args.floor_confidence_z,
        )
    result = {
        "seed": SEED, "train_rows": len(train), "test_rows": len(test),
        "train_positive_rate": float(y.mean()), "folds": args.folds,
        "search_trials": args.trials, "best_cv_average_precision": float(search.best_score_),
        "baseline_cv_average_precision": baseline_cv_ap,
        "best_params": search.best_params_, "baseline_test": baseline_test, "tuned_test": tuned_test,
        "baseline_raw_inputs_only": raw_baseline,
        "tuned_minus_baseline_test_average_precision": improvement,
        "threshold_cost_analysis": cost_analysis,
        "runtime_seconds": {
            "baseline_and_raw_baseline": round(baseline_seconds, 1),
            "hyperparameter_search": round(search_seconds, 1),
            "total": round(time.perf_counter() - started, 1),
        },
        "baseline_threshold_selection": baseline_selection, "tuned_threshold_selection": selection,
        "all_features_cv_average_precision": all_cv, "feature_ablations": ablations,
        "feature_evaluation": feature_evaluation, "engineered_features_as_a_group": group_effect,
        "engineered_features_on_linear_baseline": linear_effects,
        "excluded_features": list(excluded), "comparison_with_excluded_inputs": comparison,
        "caveat": "Threshold and ablations reuse CV after hyperparameter selection; their estimates are exploratory, not nested-CV unbiased estimates.",
    }
    joblib.dump(
        {"pipeline": best, "threshold": threshold, "input_features": INPUT_FEATURES,
         "excluded_features": list(excluded)},
        output / "model.joblib",
    )
    joblib.dump(
        {"pipeline": baseline, "threshold": baseline_threshold, "input_features": INPUT_FEATURES,
         "excluded_features": list(excluded)},
        output / "baseline_model.joblib",
    )
    pd.DataFrame(
        [{"model": name, **values} for name, values in (
            ("baseline_logistic_raw_inputs", raw_baseline["test"]),
            ("baseline_logistic", baseline_test),
            ("tuned_xgboost", tuned_test),
        )]
    ).rename(columns={
        "pr_auc_average_precision": "pr_auc", "flagged_fraction": "share_flagged",
    })[["model", "pr_auc", "roc_auc", "recall", "precision", "f1", "threshold", "share_flagged"]].to_csv(
        output / "test_metrics_comparison.csv", index=False,
    )
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
