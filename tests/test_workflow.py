import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb
from xgboost import XGBClassifier

from src.explain_and_monitor import _group_contributions, drift_summary, population_drift, rank_importance
from src.feature_report import ablation_verdict, hypothesis_report
from src.features import (
    ENGINEERED, ID, INPUT_FEATURES, HRFeatures, make_pipeline, resolve_engineered, unseen_nominal_values,
    validate_frame,
)
from src.model import BalancedXGBClassifier
from src.train import linear_feature_effects, paired_bootstrap_ci, select_threshold, threshold_cost_table
from tests.make_synthetic import make_frame


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_frame(400, 1, np.random.default_rng(42))
        cls.labels = (cls.data["Attrition"] == "Left").astype(int)

    def test_pipeline_ignores_identifier_and_handles_unseen_category(self):
        frame = self.data
        pipeline = make_pipeline(XGBClassifier(n_estimators=5, max_depth=2, n_jobs=1, random_state=42))
        y = (frame["Attrition"] == "Left").astype(int)
        pipeline.fit(frame, y)
        altered = frame.copy()
        altered[ID] += 1000000
        np.testing.assert_allclose(pipeline.predict_proba(frame), pipeline.predict_proba(altered))
        altered["Job Role"] = "previously unseen role"
        self.assertTrue(np.isfinite(pipeline.predict_proba(altered)).all())
        self.assertEqual(clone(pipeline).named_steps["features"].features, tuple(ENGINEERED))

    def test_drift_ignores_labels_and_detects_large_income_shift(self):
        base = self.data.copy()
        shifted = base.copy()
        shifted["Monthly Income"] *= 3
        shifted.drop(columns=["Attrition"], inplace=True)
        report = population_drift(base, shifted).set_index("feature")
        self.assertEqual(report.loc["Monthly Income", "alert"], "critical")
        self.assertEqual(report.loc["Age", "alert"], "ok")

    def test_threshold_uses_precision_floor_or_explicit_fallback(self):
        threshold, details = select_threshold([0, 1, 1, 0], np.array([0.1, 0.8, 0.7, 0.9]), 0.6)
        self.assertTrue(details["floor_met"])
        self.assertGreaterEqual(details["oof_precision"], 0.6)
        self.assertAlmostEqual(threshold, 0.7)
        _, details = select_threshold([0, 1], np.array([0.9, 0.1]), 0.9)
        self.assertFalse(details["floor_met"])

    def test_validation_rejects_missing_and_duplicate_identifiers(self):
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            validate_frame(self.data.drop(columns=[INPUT_FEATURES[0]]))
        duplicate = self.data.head(2).copy()
        duplicate[ID] = duplicate[ID].iloc[0]
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_frame(duplicate)
        invalid = self.data.head(2).copy()
        invalid.loc[invalid.index[0], "Number of Promotions"] = -1
        with self.assertRaisesRegex(ValueError, "invalid negative"):
            validate_frame(invalid)

    def test_shap_aggregation_conserves_total_contribution(self):
        pipeline = make_pipeline(XGBClassifier(n_estimators=5, n_jobs=1))
        pipeline.fit(self.data, (self.data["Attrition"] == "Left").astype(int))
        engineered = pipeline.named_steps["features"].transform(self.data.head(2))
        matrix = pipeline.named_steps["preprocess"].transform(engineered)
        values = np.ones_like(matrix)
        names, grouped = _group_contributions(pipeline, values)
        np.testing.assert_allclose(grouped.sum(axis=1), values.sum(axis=1))
        self.assertIn("Job Role", names)
        self.assertIn(ENGINEERED[0], names)

    def test_unknown_ordinal_level_is_rejected_and_unseen_nominal_reported(self):
        invalid = self.data.head(2).copy()
        invalid["Education Level"] = ["Bachelor's Degree", "PhD"]
        with self.assertRaisesRegex(ValueError, "Education Level contains unknown levels"):
            validate_frame(invalid)
        pipeline = make_pipeline(BalancedXGBClassifier(n_estimators=5, n_jobs=1))
        pipeline.fit(self.data, self.labels)
        novel = self.data.head(3).copy()
        novel["Job Role"] = "previously unseen role"
        self.assertEqual(unseen_nominal_values(pipeline, novel), {"Job Role": ["previously unseen role"]})
        self.assertEqual(unseen_nominal_values(pipeline, self.data), {})

    def test_preprocessing_state_comes_only_from_training_rows(self):
        train, other = self.data.iloc[:200], self.data.iloc[200:].copy()
        other["Monthly Income"] = other["Monthly Income"] * 100
        pipeline = make_pipeline(BalancedXGBClassifier(n_estimators=5, n_jobs=1))
        pipeline.fit(train, self.labels.iloc[:200])
        imputer = pipeline.named_steps["preprocess"].named_transformers_["numeric"].named_steps["impute"]
        before = imputer.statistics_.copy()
        pipeline.predict_proba(other)
        np.testing.assert_array_equal(imputer.statistics_, before)
        income_position = list(imputer.feature_names_in_).index("Monthly Income")
        self.assertEqual(before[income_position], train["Monthly Income"].median())

    def test_peer_pay_medians_come_only_from_fitted_rows(self):
        train = self.data.iloc[:300].copy()
        train["Job Role"], train["Job Level"] = "A", "Mid"
        train["Monthly Income"] = np.arange(1000, 1300)
        transformer = HRFeatures(features=("pay_vs_peer_median",)).fit(train)
        self.assertEqual(transformer.peer_medians_, {("A", "Mid"): 1149.5})
        probe = self.data.iloc[300:303].copy()
        probe["Job Role"], probe["Job Level"], probe["Monthly Income"] = ["A", "A", "Z"], ["Mid", "Mid", "Mid"], 2299
        ratio = transformer.transform(probe)["pay_vs_peer_median"]
        np.testing.assert_allclose(ratio.iloc[:2], 2299 / 1149.5)
        np.testing.assert_allclose(ratio.iloc[2], 2299 / transformer.overall_median_)
        self.assertEqual(transformer.peer_medians_, {("A", "Mid"): 1149.5})

    def test_ablation_verdict_requires_a_material_win_in_every_fold(self):
        win = ablation_verdict([0.85, 0.86, 0.85], [0.84, 0.85, 0.84])
        self.assertEqual(win["verdict"], "improves validation AP")
        mixed = ablation_verdict([0.85, 0.84, 0.85], [0.84, 0.85, 0.84])
        self.assertEqual(mixed["verdict"], "no reliable improvement")
        tiny = ablation_verdict([0.8401, 0.8402, 0.8401], [0.84, 0.84, 0.84])
        self.assertEqual(tiny["verdict"], "small but consistent gain (below materiality threshold)")
        self.assertEqual(
            ablation_verdict([0.84, 0.8402, 0.8399], [0.84, 0.84, 0.84])["verdict"], "no reliable improvement",
        )

    def test_hypothesis_report_flags_supported_and_opposite_directions(self):
        data = self.data.copy()
        data["Attrition"] = np.where(
            (data["Years at Company"] <= 2) ^ (data["Overtime"] == "Yes").values, "Left", "Stayed",
        )
        report = hypothesis_report(data)
        self.assertEqual(set(report), set(ENGINEERED))
        self.assertIn(report["early_tenure"]["data_check"], {"supported", "opposite"})
        self.assertEqual(set(report["income_per_level"]["spearman_with_inputs"]), {"Monthly Income", "Job Level"})

    def test_linear_feature_effects_report_group_and_single_feature_verdicts(self):
        cv = StratifiedKFold(2, shuffle=True, random_state=0)
        effects = linear_feature_effects(self.data[INPUT_FEATURES], self.labels, cv, ("Gender",))
        self.assertEqual(effects["folds"], 2)
        self.assertEqual(set(effects["add_one_to_raw_inputs"]), set(ENGINEERED))
        self.assertIn("verdict", effects["all_engineered"])
        self.assertEqual(len(effects["all_engineered"]["fold_delta_ap"]), 2)

    def test_precision_margin_picks_a_stricter_threshold_with_a_lower_bound_above_the_floor(self):
        rng = np.random.default_rng(1)
        probability = rng.random(3000)
        y = (rng.random(3000) < probability).astype(int)
        plain, plain_details = select_threshold(y, probability, 0.7)
        safe, safe_details = select_threshold(y, probability, 0.7, confidence_z=1.645)
        self.assertGreaterEqual(safe, plain)
        self.assertGreaterEqual(safe_details["oof_precision_lower_bound"], 0.7)
        self.assertLessEqual(safe_details["oof_precision_lower_bound"], safe_details["oof_precision"])
        self.assertLessEqual(safe_details["oof_recall"], plain_details["oof_recall"])

    def test_paired_bootstrap_detects_a_better_model_and_a_tie(self):
        rng = np.random.default_rng(2)
        y = rng.integers(0, 2, 2000)
        weak = rng.random(2000)
        strong = 0.6 * y + 0.4 * rng.random(2000)
        gain = paired_bootstrap_ci(y, weak, strong, 200, 0)
        self.assertGreater(gain["ci95_low"], 0)
        self.assertEqual(gain["share_of_resamples_b_better"], 1.0)
        tie = paired_bootstrap_ci(y, weak, weak, 50, 0)
        self.assertEqual((tie["ci95_low"], tie["ci95_high"]), (0.0, 0.0))

    def test_threshold_cost_table_finds_the_cost_optimal_cut_and_scores_the_chosen_one(self):
        y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
        probability = np.array([0.9, 0.8, 0.4, 0.7, 0.3, 0.2, 0.1, 0.05])
        row = threshold_cost_table(y, probability, y, probability, 0.8, (1.0, 5.0))
        cheap, valuable = row
        self.assertEqual(cheap["breakeven_marginal_precision"], 1.0)
        self.assertAlmostEqual(cheap["cost_optimal_precision"], 1.0)
        self.assertLess(valuable["cost_optimal_threshold_oof"], cheap["cost_optimal_threshold_oof"])
        self.assertAlmostEqual(valuable["net_benefit_per_1000_at_chosen_threshold_oof"], (5 * 2 - 2) / 8 * 1000)
        self.assertLessEqual(
            valuable["net_benefit_per_1000_at_chosen_threshold_oof"],
            valuable["net_benefit_per_1000_at_optimum_oof"],
        )

    def test_shap_contributions_add_up_to_the_model_score_and_rank_features(self):
        pipeline = make_pipeline(BalancedXGBClassifier(n_estimators=10, n_jobs=1))
        pipeline.fit(self.data, self.labels)
        sample = self.data.head(20)
        matrix = pipeline.named_steps["preprocess"].transform(pipeline.named_steps["features"].transform(sample))
        booster = pipeline.named_steps["model"].get_booster()
        contributions = booster.predict(xgb.DMatrix(matrix), pred_contribs=True)
        margin = booster.predict(xgb.DMatrix(matrix), output_margin=True)
        np.testing.assert_allclose(contributions.sum(axis=1), margin, rtol=1e-4, atol=1e-4)
        names, grouped = _group_contributions(pipeline, contributions[:, :-1])
        ranked = rank_importance(names, grouped)
        self.assertEqual(ranked["rank"].iloc[0], 1)
        self.assertTrue(ranked["mean_abs_shap_log_odds"].is_monotonic_decreasing)
        self.assertEqual(set(ranked.loc[ranked["is_engineered"], "feature"]), set(ENGINEERED))

    def test_drift_uses_ks_for_numeric_and_chi_square_for_categorical_and_summarises(self):
        same = population_drift(self.data, self.data.drop(columns=["Attrition"]))
        self.assertEqual(set(same.loc[same["type"] == "numeric", "test"]), {"KS + PSI"})
        self.assertEqual(set(same.loc[same["type"] != "numeric", "test"]), {"chi-square + PSI"})
        self.assertTrue((same["alert"] == "ok").all())
        self.assertLess(same["psi"].max(), 1e-3)
        self.assertEqual(drift_summary(same)["status"], "ok")

        shifted = self.data.copy()
        shifted["Work-Life Balance"] = "Poor"
        shifted["Monthly Income"] = shifted["Monthly Income"] * 3
        report = population_drift(self.data, shifted).set_index("feature")
        self.assertEqual(report.loc["Work-Life Balance", "test"], "chi-square + PSI")
        self.assertGreater(report.loc["Work-Life Balance", "effect_size"], 0.5)
        self.assertGreater(report.loc["Monthly Income", "effect_size"], 0.5)
        summary = drift_summary(report.reset_index())
        self.assertEqual(summary["status"], "critical")
        self.assertEqual(set(summary["critical_features"]), {"Work-Life Balance", "Monthly Income"})

    def test_small_noisy_batches_do_not_alert_unless_the_shift_is_significant(self):
        for seed in range(10):
            batch = self.data.sample(30, random_state=seed)
            report = population_drift(self.data, batch)
            noisy = report[(report["psi_level"] != "ok") & (report["p_value"] >= 0.01 / len(INPUT_FEATURES))]
            self.assertTrue((noisy["alert"] == "ok").all())
            self.assertNotEqual(drift_summary(report)["status"], "critical")

    def test_class_weight_is_computed_from_each_fit_labels(self):
        features = np.random.default_rng(0).normal(size=(60, 3))
        y = np.array([1] * 10 + [0] * 50)
        model = BalancedXGBClassifier(balance_classes=True, n_estimators=3).fit(features, y)
        self.assertAlmostEqual(model.scale_pos_weight_, 5.0)
        self.assertEqual(clone(model).fit(features, 1 - y).scale_pos_weight_, 0.2)
        self.assertEqual(BalancedXGBClassifier(n_estimators=3).fit(features, y).scale_pos_weight_, 1.0)

    def test_excluded_inputs_never_reach_the_model(self):
        excluded = ("Gender", "Marital Status", "Overtime")
        self.assertNotIn("overtime_low_satisfaction", resolve_engineered(excluded))
        with self.assertRaisesRegex(ValueError, "Unknown features"):
            resolve_engineered(["Not a column"])
        pipeline = make_pipeline(BalancedXGBClassifier(n_estimators=5, n_jobs=1), excluded=excluded)
        pipeline.fit(self.data, self.labels)
        altered = self.data.copy()
        altered["Gender"] = "No"
        altered["Marital Status"] = "Yes"
        altered["Overtime"] = "No"
        np.testing.assert_allclose(pipeline.predict_proba(self.data), pipeline.predict_proba(altered))
        engineered = pipeline.named_steps["features"].transform(self.data.head(2))
        matrix = pipeline.named_steps["preprocess"].transform(engineered)
        names, grouped = _group_contributions(pipeline, np.ones_like(matrix))
        self.assertFalse(set(excluded) & set(names))
        self.assertEqual(grouped.shape[1], len(names))

    def test_saved_bundle_scores_identically_through_the_cli(self):
        pipeline = make_pipeline(BalancedXGBClassifier(balance_classes=True, n_estimators=5, n_jobs=1))
        pipeline.fit(self.data, self.labels)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            model_path, input_path, output_path = folder / "m.joblib", folder / "in.csv", folder / "out.csv"
            joblib.dump({"pipeline": pipeline, "threshold": 0.4, "input_features": INPUT_FEATURES}, model_path)
            self.data.drop(columns=["Attrition"]).to_csv(input_path, index=False)
            root = Path(__file__).resolve().parent.parent
            invocations = {
                "module": ([sys.executable, "-m", "src.predict"], root),
                "script": ([sys.executable, str(root / "src" / "predict.py")], root),
                "script_from_elsewhere": ([sys.executable, str(root / "src" / "predict.py")], folder),
            }
            for name, (command, cwd) in invocations.items():
                output_path = folder / f"out_{name}.csv"
                subprocess.run(
                    command + ["--input", str(input_path), "--output", str(output_path), "--model", str(model_path)],
                    check=True, capture_output=True, cwd=cwd,
                )
                scored = pd.read_csv(output_path)
                expected = pipeline.predict_proba(self.data[INPUT_FEATURES])[:, 1]
                self.assertEqual(list(scored.columns), [ID, "attrition_probability", "high_risk_flag"])
                np.testing.assert_allclose(scored["attrition_probability"], expected)
                np.testing.assert_array_equal(scored["high_risk_flag"], (expected >= 0.4).astype(int))
                np.testing.assert_array_equal(scored[ID], self.data[ID])

    def test_cli_reads_paths_from_environment_variables_like_a_cloud_run_job(self):
        pipeline = make_pipeline(BalancedXGBClassifier(n_estimators=5, n_jobs=1))
        pipeline.fit(self.data, self.labels)
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            joblib.dump({"pipeline": pipeline, "threshold": 0.5, "input_features": INPUT_FEATURES}, folder / "m.joblib")
            self.data.drop(columns=["Attrition"]).to_csv(folder / "in.csv", index=False)
            environment = {**os.environ, "BATCH_INPUT": str(folder / "in.csv"),
                           "BATCH_OUTPUT": str(folder / "nested" / "out.csv"), "MODEL_PATH": str(folder / "m.joblib")}
            subprocess.run([sys.executable, str(root / "src" / "predict.py")], check=True, capture_output=True,
                           env=environment, cwd=folder)
            self.assertEqual(len(pd.read_csv(folder / "nested" / "out.csv")), len(self.data))
            missing = subprocess.run([sys.executable, str(root / "src" / "predict.py")], capture_output=True,
                                     text=True, env={k: v for k, v in os.environ.items() if not k.startswith("BATCH_")})
            self.assertEqual(missing.returncode, 2)
            self.assertIn("BATCH_INPUT", missing.stderr)

    def test_cli_reports_missing_columns_and_missing_model_without_a_traceback(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            bad_input = folder / "bad.csv"
            self.data.drop(columns=["Attrition", INPUT_FEATURES[0]]).to_csv(bad_input, index=False)
            cases = {
                "Missing required columns": ["--input", str(bad_input), "--model", str(root / "artifacts" / "model.joblib")],
                "No such file": ["--input", str(bad_input.with_name("absent.csv"))],
            }
            for expected_message, arguments in cases.items():
                run = subprocess.run(
                    [sys.executable, str(root / "src" / "predict.py"), "--output", str(folder / "o.csv")] + arguments,
                    capture_output=True, text=True, cwd=folder,
                )
                self.assertEqual(run.returncode, 1)
                self.assertIn(expected_message, run.stderr)
                self.assertNotIn("Traceback", run.stderr)
                self.assertFalse((folder / "o.csv").exists())


if __name__ == "__main__":
    unittest.main()
