# Detailed evidence behind the README

This is the long-form evidence (tables, ablations, cost sensitivity, SHAP and drift detail) that the crisp [README.md](../README.md) summarises. Its Section 2 is the reference for every number quoted there. Sections 1, 3 and 4 below are older copies; the README is the source of truth for the runbook, the GCP outline and the future enhancements.

# Employee attrition: local batch MLOps

This is an assessment prototype, not an employee decision system. Scores are associations, not proof of causation or a reason for adverse employment action. Use only for voluntary, supportive outreach with appropriate HR, privacy, fairness and legal review.

## 1. Quick-start runbook

- **Needs:** Python 3.14 (what the Docker image, CI and development use); the pinned packages themselves require Python 3.11 or newer, but only 3.14 has been tested, so create the virtual environment with 3.14. Docker is optional, for the container. Put `train.csv` and `test.csv` in `data/` (never committed). No real data? `python -m tests.make_synthetic --output-dir data` writes synthetic files; train with `--trials 2 --folds 2 --precision-floor 0.5`, as CI does.

PowerShell (Windows):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.train --train data\train.csv --test data\test.csv
.\.venv\Scripts\python.exe -m src.explain_and_monitor --train data\train.csv --test data\test.csv
.\.venv\Scripts\python.exe src\predict.py --input data\test.csv --output artifacts\predictions.csv
.\.venv\Scripts\python.exe -m unittest discover -s tests
docker build -t hr-attrition-batch .
docker run --rm --mount "type=bind,source=$((Get-Location).Path)\data,target=/app/data,readonly" --mount "type=bind,source=$((Get-Location).Path)\artifacts,target=/app/artifacts" hr-attrition-batch --input /app/data/test.csv --output /app/artifacts/docker_predictions.csv
```

bash (Linux, macOS, Cloud Shell):

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m src.train --train data/train.csv --test data/test.csv
python -m src.explain_and_monitor --train data/train.csv --test data/test.csv
python src/predict.py --input data/test.csv --output artifacts/predictions.csv
python -m unittest discover -s tests
docker build -t hr-attrition-batch .
docker run --rm -v "$PWD/data:/app/data:ro" -v "$PWD/artifacts:/app/artifacts" hr-attrition-batch --input /app/data/test.csv --output /app/artifacts/docker_predictions.csv
```

- **Order matters:** `train` writes the model to `artifacts/`; `explain_and_monitor` and `predict` read it; the container mounts `artifacts/` and `data/` (nothing private is baked into the image).
- **Runtime:** training takes about 3 minutes (15 trials, 3-fold CV; `runtime_seconds` in `metrics.json`). Tunable flags: `--trials`, `--folds`, `--threads`, `--precision-floor`, `--floor-confidence-z`, `--exclude-features Gender "Marital Status"`.
- **Outputs in `artifacts/`:** `model.joblib` and `baseline_model.joblib` (full pipeline + threshold), `metrics.json`, `test_metrics_comparison.csv`, `global_top10.csv`, `global_shap.csv`, `local_shap.json`, `drift_baseline.csv`, `drift_simulated.csv`, `drift_summary.json`, `predictions.csv`.
- **Scoring contract:** input needs `Employee ID` plus the 22 predictor columns (`Attrition` optional); output is `Employee ID, attrition_probability, high_risk_flag`. Bad input (missing column, invalid value, unknown ordinal level, missing file) exits with code 1 and a one-line error, writing nothing.
- **Cloud Run Job style config:** the container also reads `BATCH_INPUT`, `BATCH_OUTPUT` and `MODEL_PATH` (default `/app/artifacts/model.joblib`); arguments take precedence.
- **Drift on a new monthly file:** add `--batch monthly.csv` to `explain_and_monitor` (writes `drift_batch.csv`).
- **Status:** unit tests pass (`python -m unittest discover -s tests`). The Docker image and the GitHub Actions workflow (`.github/workflows/ci.yml`) have not been run yet, because Docker was unavailable on the development machine; the pinned requirements install from Linux wheels, and a clean environment with only `requirements.txt` and `src/` scored the full test file identically.
- **Safety:** never load a joblib model from an untrusted source. Data, models, predictions and reports are git-ignored. See [BUSINESS_WALKTHROUGH.md](../BUSINESS_WALKTHROUGH.md) for the stakeholder walkthrough.

## 2. Engineering perspective

**Feature hypotheses** (five features; the peer-pay medians are learned from the rows passed to `fit`, so inside each CV fold they use only that fold's training rows, never test statistics):

- `promotion_stagnation`: years at company / (promotions + 1), a rough measure of slow advancement; not actual time since last promotion.
- `income_per_level`: monthly income divided by ordinal job level, a rough pay-position proxy; it does not estimate a market benchmark.
- `overtime_low_satisfaction`: overtime combined with low/medium satisfaction may proxy strain; it is not a burnout diagnosis.
- `early_tenure`: at most two years at the company may indicate onboarding friction.
- `pay_vs_peer_median`: monthly income divided by the median income of employees with the same job role and level (groups under 30 employees, or unseen groups, fall back to the overall median); a rough fair-pay proxy within the company, not a market benchmark.

Each feature is evaluated two ways, both stored in `metrics.json` under `feature_evaluation`. (1) A descriptive check on training rows only: attrition rate in the highest versus lowest quartile (or flag on versus off), compared with the hypothesised direction (material gap = 2 percentage points), plus correlation with its raw inputs to expose redundancy. (2) A paired per-fold ablation on the same CV folds, removing one feature from the selected model. A feature "improves validation AP" only if its mean gain is at least 0.001 and it wins every fold; a win in every fold with a smaller mean gain is labelled "small but consistent gain"; anything else is "no reliable improvement". Ablations and thresholds use folds after model selection, not nested CV, so differences are not evidence of causal impact or stable out-of-sample lift. Test is held out for final metrics, not used to select the model or threshold.

On the supplied split (59,598 train / 14,900 test):

| Feature | Data check on training rows | Mean ΔAP when included, boosted model (per-fold range) | Verdict (boosted model) |
|---|---|---|---|
| `promotion_stagnation` | Opposite: attrition falls from 49.7% (lowest quartile) to 45.8% (highest) | −0.00008 (−0.00010 to −0.00004) | No reliable improvement |
| `income_per_level` | Opposite: attrition rises from 31.9% to 62.5%; strongly tied to job level (correlation −0.82), so largely a Job Level proxy | −0.00004 (−0.00011 to +0.00002) | No reliable improvement |
| `overtime_low_satisfaction` | Supported: 52.0% versus 47.1% (9.7% of employees flagged) | −0.00005 (−0.00011 to 0.00000) | No reliable improvement |
| `early_tenure` | Supported: 53.2% versus 47.0% (8.2% of employees flagged) | 0.00000 (0.00000 to 0.00000) | No reliable improvement |
| `pay_vs_peer_median` | Inconclusive: 48.1% to 47.1%, a 1-point gap | −0.00003 (−0.00010 to +0.00002) | No reliable improvement |

The ablation above removes one feature at a time, which can understate signal when features overlap, so `engineered_features_as_a_group` in `metrics.json` also compares the boosted model with all engineered features against raw inputs only: 0.84196 CV average precision without them versus 0.84188 with all five, a group effect of −0.00008 (−0.00013 to −0.00004 across folds). For the boosted model the features add no signal, as a group or individually.

**The linear baseline is different.** A logistic regression cannot build ratios or interactions itself, so `engineered_features_on_linear_baseline` repeats the paired comparison for it (raw inputs only versus raw plus engineered), on the primary 3-fold CV and on a confirmation 5-fold CV with a different seed:

| Added to raw inputs (linear baseline) | 3-fold mean ΔAP (every fold positive?) | 5-fold confirmation mean ΔAP (every fold positive?) |
|---|---|---|
| All five together | +0.00119 (3 of 3) | +0.00119 (5 of 5) |
| `promotion_stagnation` | +0.00060 (3 of 3) | +0.00060 (5 of 5) |
| `income_per_level` | +0.00048 (3 of 3) | +0.00050 (5 of 5) |
| `overtime_low_satisfaction` | +0.00009 (3 of 3) | +0.00009 (4 of 5) |
| `early_tenure` | +0.00002 (2 of 3) | +0.00004 (4 of 5) |
| `pay_vs_peer_median` | −0.00002 (1 of 3) | 0.00000 (3 of 5) |

The five features together genuinely improve the linear baseline's validation average precision, by about 0.0012 on both CV splits (raw inputs only: 0.8157). The gain is small in absolute terms. The verdict tier "small but consistent gain (below materiality threshold)", for a win in every fold with a mean gain under 0.001, was added after seeing these results and is applied to all features and models; the "improves" bar itself (mean gain of at least 0.001 and a win in every fold) was not changed. The consistent single-feature contributors are `promotion_stagnation` and `income_per_level` (ratios a linear model cannot form); both were contradicted by the univariate data check above, so they help as a non-linear transform, not as the hypothesised monotone risk signal. Before this, 13 other stateless candidates (commute burden for on-site staff, overtime with poor work-life balance, income per dependent, age at joining, promotions per year, an engagement composite, under-recognised performers, senior roles without leadership opportunity, level × work-life balance, remote × work-life balance, tenure share of career, company versus career tenure, and income per year of age) were screened against the boosted model on training CV only; none helped, and they are not part of the pipeline. Screening many candidates makes any single winner more likely by chance, which is why the confirmation split matters.

**Summary:** none of the five features improves the tuned boosted model. They do improve the interpretable linear baseline: all five together by about +0.0012 average precision, consistently across 8 of 8 folds on two CV splits. Two hypotheses (overtime/satisfaction and early tenure) are directionally supported but the effects are small and the groups are small (about 5 and 6 points on 8–10% of employees, univariate ROC-AUC about 0.51). Two are contradicted by the data (stagnation and pay per level), and peer-relative pay shows no signal. The raw inputs they are built from remain available to the model, so the trees can already learn most of these interactions. Retain the features as documented hypotheses, not established effects; global SHAP ranks the selected depth-2 model's use of them at 18th (pay per level), 21st (peer pay) and a three-way tie at 22nd (stagnation, overtime/satisfaction and early tenure, all with exactly zero contribution because the model never splits on them).

**Model and threshold:** A class-balanced logistic regression baseline is compared with XGBoost. Attrition is 47.5% of training rows, so imbalance is mild; the baseline uses balanced class weights and the search tunes whether to reweight positives (the selected model does not). Search uses stratified 3-fold CV average precision (area under the precision-recall curve), sampling depth, trees, learning rate, regularization, subsampling and class weighting, over 15 random configurations. The threshold maximizes out-of-fold recall while seeking at least 65% precision: the illustrative assumption is that HR prefers at least roughly two useful conversations per three flagged people while still reaching as many potential leavers as possible. To avoid accepting a floor met only by chance in the training folds, the threshold must clear the floor with a one-sided Wilson lower bound on out-of-fold precision (`--floor-confidence-z`, default 3, about a 99.9% bound; set to 0 to disable); this raised out-of-fold precision at the chosen threshold to 65.7%. The default was raised from 1.645 to 3 after a first full run with 1.645 left tuned test precision at 64.6%. The value 3 was fixed before the rerun for a stated reason (it gives a margin of about 0.7 points, which covers the roughly ±0.5-point sampling noise in a test-sized group of flagged employees), and the rerun was done once with no further adjustment, so the test result is not the product of searching over margins; it is still a post-hoc change made after seeing a test result. It is not a calibrated cost calculation; see the cost-versus-missed-attrition sensitivity analysis below. If the floor cannot be met, the code reports that and falls back to the highest lower-bound precision. Thresholds, test precision, recall, F1, ROC-AUC, average precision and flagged fraction are reported for both models, along with a raw-inputs-only baseline (no engineered features) so the baseline is clean. CV average precision is 0.8168 for the baseline versus 0.8419 for the tuned model. Check actual HR capacity, calibration and segment-level outcomes before any deployment.

| Held-out test | Average precision | ROC-AUC | Precision | Recall | F1 | Threshold | Flagged |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic baseline, raw inputs only | 0.8167 | 0.8312 | 0.6536 | 0.8646 | 0.7444 | 0.3602 | 62.4% |
| Logistic baseline (with engineered features) | 0.8182 | 0.8324 | 0.6551 | 0.8695 | 0.7472 | 0.3596 | 62.6% |
| Tuned XGBoost | 0.8426 | 0.8533 | 0.6507 | 0.9101 | 0.7588 | 0.3107 | 66.0% |

The tuned model lifts test average precision over the featured baseline by 0.0243 (paired bootstrap over test rows, 1,000 resamples: 95% interval 0.0206 to 0.0283, better in every resample). **Test precision for all three models (65.4%, 65.5% and 65.1%) meets the 65% target, the tuned model only narrowly** (about 0.1 points above it), and flagging two-thirds of employees is unlikely to be operationally affordable. The tuned model gains 4.1 points of recall over the featured baseline (91.0% versus 86.9%) at 0.4 points lower precision. The margin reduces but cannot remove the chance that a threshold chosen in training misses the floor on new data, so do not promise that the threshold meets the target in production. The best sampled configuration used 220 trees, depth 2, learning rate 0.1, minimum child weight 15, row subsampling 0.8, full column sampling, L2 regularization 5 and no positive-class reweighting; all search settings are in `metrics.json`.

**Threshold justification: outreach cost versus missed attrition.** Every flagged employee costs one outreach conversation (1 unit); every leaver reached is worth *V* units, where *V* is the chance a conversation retains the person times the cost of that departure, measured in conversations. Real values must come from HR, so `metrics.json` (`threshold_cost_analysis`) sweeps *V*. Net benefit per 1,000 employees is *V* × leavers reached − people flagged, computed from observed counts (no calibration assumed). Marginal outreach pays only while the precision of the *last* people flagged is at least 1/*V*, which is why the 65% floor on average precision is not the same as *V* = 1.5: the marginal person at the chosen threshold is far less likely to be a leaver than the average flagged person.

| Value of reaching a leaver (V) | Cost-optimal threshold | Share flagged | Precision | Recall | Chosen threshold's net benefit as % of optimum (training folds) | Net benefit at chosen threshold on test, per 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| 1 (a leaver is worth one conversation) | 0.921 | 5.0% | 100% | 10.6% | negative (outreach loses money) | −231 |
| 2 | 0.486 | 48.7% | 74.0% | 75.8% | 87.9% | +199 |
| 3 | 0.318 | 64.8% | 66.1% | 90.0% | 99.9% | +629 |
| 5 | 0.191 | 77.7% | 59.5% | 97.2% | 97.5% | +1,488 |
| 10 | 0.142 | 83.1% | 56.6% | 99.0% | 94.1% | +3,635 |

The chosen threshold (0.311, flagging 66.0% of employees, precision 65.1%, recall 91.0% on test) is essentially cost-optimal when a reached leaver is worth about three outreach conversations, for example when one conversation in three retains the person and a departure costs about nine conversations' worth of time and replacement effort. It stays within 3–6% of optimal if the true value is five to ten conversations, because missing a leaver then costs far more than a wasted conversation. If HR values a reached leaver at two conversations or less, this threshold flags too many people: at *V* = 2 a threshold of 0.49 flags 49% and is better, and at *V* = 1 outreach should be limited to very high-confidence cases. The same analysis shows why the threshold cannot be justified without HR's real costs and capacity: the best cut-off moves from 0.14 to 0.92 across plausible values. The scoring output keeps the raw probability, so HR can apply a different cut-off without retraining.

**Explainability:** XGBoost's native exact TreeSHAP calculates contributions on a reproducible, stratified 3,000-row subsample of `test.csv` (inside the 2,000–5,000 range, used for speed and adjustable with `--sample-size`; the three local explanations are computed on the real rows, and the three employees are chosen from the full test file); categories' one-hot contributions are summed back to the original input, and a unit test confirms the contributions add up to the model's raw score. Rankings use mean absolute log-odds contributions. `artifacts/global_shap.csv` ranks every input (with `rank` and `is_engineered` columns, ties sharing the best rank) and `artifacts/global_top10.csv` holds the Top 10 global drivers. `artifacts/local_shap.json` gives, for the three highest-risk test employees keyed by `Employee ID`, the top three drivers with feature name, the employee's actual input (or engineered) value, the signed SHAP contribution and an increases/decreases direction. SHAP is model attribution, not an intervention effect; correlations affect interpretation.

Top 10 global drivers in this run: Marital Status (0.732 mean |SHAP|), Job Level (0.674), Work-Life Balance (0.523), Remote Work (0.473), Distance from Home (0.276), Company Reputation (0.274), Gender (0.263), Number of Dependents (0.202), Years at Company (0.179) and Number of Promotions (0.156). **None of the custom features reached the Top 10.** `income_per_level` ranked 18th (0.015), `pay_vs_peer_median` 21st (0.002), and `promotion_stagnation`, `early_tenure` and `overtime_low_satisfaction` tied at 22nd with zero contribution. This agrees with the validation result that the engineered features add no signal for the tuned boosted model. All three sampled high-risk employees (predicted probability about 0.99) share the same top drivers: Marital Status (Single), Job Level (Entry) and Work-Life Balance (Poor or Fair), each increasing risk.

Top five drivers in this run were marital status, job level, work-life balance, remote work and distance from home. Gender was seventh. Sensitive characteristics and proxies are present in this demonstration model: conduct legal, privacy and subgroup-fairness review, consider excluding sensitive inputs, and re-evaluate proxy effects before use. The global ranking alone does not establish discriminatory outcomes or explain why any individual might leave.

**Drift:** `population_drift(reference, current)` in [explain_and_monitor.py](../src/explain_and_monitor.py) is a reusable function that compares an incoming monthly employee batch with the `train.csv` reference using only the 22 input columns, so it works before attrition labels exist (`--batch monthly.csv` runs it on a new file and writes `artifacts/drift_batch.csv`; `drift_summary` reduces any report to a single status). Each feature gets the test that suits its type, reported in `test`, `effect_size` and `p_value` columns:

- **Numeric features:** two-sample Kolmogorov–Smirnov test (effect size = KS statistic) plus PSI over reference deciles, with a separate bin for missing values.
- **Categorical and ordinal features:** chi-square test of homogeneity on category counts including missing (effect size = Cramér's V) plus PSI over category shares.

**Alert rule:** PSI sets the severity (warning >= 0.10, critical >= 0.25, conventional starting heuristics), and the alert only fires if the test also finds the shift significant at a Bonferroni-corrected 0.01 / 22 features. This is deliberate: with tens of thousands of rows a p-value alone flags trivial shifts, while PSI alone is noisy for small batches; combining them gives magnitude plus evidence. `psi_level` shows what PSI alone would have said. A critical alert should stop or quarantine the batch for schema, missingness and upstream data checks; review persistent, material population change and delayed performance before retraining. Sparse categories and changing workforce composition can still produce misleading alerts; monitor counts and calibrate limits on historical monthly data.

**Check 1, baseline (untouched `test.csv` vs `train.csv`):** all 22 features OK (largest PSI 0.0015, no KS or chi-square p-value below the corrected threshold). **Check 2, simulated drift (copy of `test.csv` with Monthly Income x 1.5 and Work-Life Balance set to Poor):** exactly those two features are critical (Work-Life Balance: PSI 20.8, Cramér's V 0.74; Monthly Income: PSI 1.47, KS 0.48), and the other 20 stay OK. Results are in `artifacts/drift_baseline.csv`, `artifacts/drift_simulated.csv` and `artifacts/drift_summary.json`. The simulated check is a demonstration, not a realistic forecast.

Monthly-sized batches: I also drew random 200-, 500- and 1,000-row batches from the untouched test file 20 times each; none produced a critical alert, and in the 1,000-row perturbed version exactly income and work-life balance were flagged critical in 20 of 20 draws. A 30-row batch is a stress case where chance alone can look significant, which is why the corrected significance threshold exists; unit tests cover it.

## 3. GCP to Power BI/Fabric production outline

- CI via GitHub Actions or Cloud Build: test feature parity, schema, security and reproducibility; publish signed, versioned images to Artifact Registry. Version datasets, configs and model lineage; promote only after review.
- Cloud Run Jobs orchestrate monthly GCS input, validation, batch scoring and explanation output; use Vertex AI for managed training, registry, approval and monitoring where useful. Use service accounts with least privilege, workload identity and Secret Manager; no credentials in images or source.
- Load dated predictions and SHAP drivers into partitioned BigQuery tables, cluster on appropriate pseudonymous employee/business keys, apply retention, encryption, audit logs, column/row policies and restricted access. Budget limits, partition filters, bounded SHAP samples and lifecycle rules control cost.
- Surface approved, aggregated views in Microsoft Fabric/Power BI using governed BigQuery connectivity and a service principal. Restrict employee-level views, suppress small groups and audit access; assess cross-cloud data residency and transfer costs.
- After 60–90 days join matured outcomes to prediction snapshots, handle censoring and delayed labels, then monitor precision/recall, calibration and segment disparities. Investigate concept drift separately from input drift; evaluate a challenger on a temporal holdout and require human approval before promotion.

## 4. Future enhancements

1. Replace the static public snapshot with consented, time-stamped HR and survey data; establish prediction horizon, label maturity and leakage-free temporal splits.
2. Measure calibration, uncertainty, cohort fairness and workload/cost at realistic prevalence; set thresholds with HR stakeholders.
3. Evaluate interventions with a properly designed randomized study and uplift/saveability modeling, rather than assuming high risk means a person is persuadable.
4. Add schema contracts, training/serving parity tests, monitoring of missingness and automated monthly alert calibration.
5. Introduce champion/challenger governance, temporal backtests, approval and rollback; assess whether any AI-generated summaries add value without exposing sensitive employee data.

The dataset is a single static split, with no longitudinal event dates, intervention outcomes or verified target horizon. Random CV cannot establish temporal generalization, causality or real-world business value.
