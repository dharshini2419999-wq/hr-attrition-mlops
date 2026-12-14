# Employee attrition: local batch MLOps

This is an assessment prototype, not an employee decision system. Scores are associations, not proof of causation or a reason for adverse employment action. Use only for voluntary, supportive outreach with appropriate HR, privacy, fairness and legal review.

## 1. Quick-start runbook

- **Needs:** Python 3.14; Docker (optional, for the container). Put `train.csv` and `test.csv` in `data/` (never committed). No real data? `python -m tests.make_synthetic --output-dir data` writes synthetic files; train with `--trials 2 --folds 2 --precision-floor 0.5`, as CI does.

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
- **Status:** unit tests pass (`python -m unittest discover -s tests`). The Docker image (`python:3.14.3-slim`) was built and run on Windows with Docker Desktop: the container scored all 14,900 rows of `test.csv` (threshold 0.310709) into a 14,901-line file with the header `Employee ID,attrition_probability,high_risk_flag`. The GitHub Actions workflow (`.github/workflows/ci.yml`) has not been run yet.
- **Safety:** never load a joblib model from an untrusted source. Raw CSVs (`data/`) and scored prediction files are git-ignored; the trained pipelines and reports in `artifacts/` are committed (they hold no raw rows) so a fresh clone can run `predict.py` and the container without retraining. See [BUSINESS_WALKTHROUGH.md](BUSINESS_WALKTHROUGH.md) for the stakeholder walkthrough and [docs/EVIDENCE.md](docs/EVIDENCE.md) for the full tables behind Section 2.

## 2. Engineering perspective and trade-offs

**Feature engineering: hypotheses, and what worked vs. what didn't** (five features; peer-pay medians are fitted on training rows only)

- `promotion_stagnation` (years ÷ (promotions + 1)): slow progression drives exits. **Data contradicted it:** attrition falls from 49.7% to 45.8% across quartiles.
- `income_per_level` (income ÷ job level): underpaid for the level drives exits. **Contradicted:** attrition rises from 31.9% to 62.5%, and the feature mostly mirrors Job Level (correlation −0.82).
- `overtime_low_satisfaction`: overtime plus low satisfaction signals strain. **Modestly supported:** 52.0% vs 47.1% left.
- `early_tenure` (2 years or less): onboarding friction. **Modestly supported:** 53.2% vs 47.0% left.
- `pay_vs_peer_median` (income ÷ median for the same role and level): unfair pay drives exits. **No signal:** 48.1% to 47.1%.
- **Improved the tuned XGBoost?** No. All five together change CV average precision by −0.00008, and none reached the SHAP Top 10 (ranks 18, 21 and a tie at 22). Trees already learn these interactions from the raw columns.
- **Improved the linear baseline?** Yes, slightly: all five together add +0.0012 average precision, winning every fold on two CV splits (8 of 8). `promotion_stagnation` (+0.0006) and `income_per_level` (+0.0005) carry it, as non-linear transforms rather than as hypothesised. The other three add nothing reliable.
- 13 further candidate features were screened on training CV only; none helped and none are in the pipeline.

**Model tuning and thresholding**

- **Models:** class-balanced logistic regression baseline vs. XGBoost tuned by a 15-trial `RandomizedSearchCV` (stratified 3-fold CV, scored on PR-AUC; about a minute of search).
- **Key hyperparameters tuned:** trees (100–220), depth (2–5), learning rate (0.03–0.1), min child weight (1–15), row and column subsampling, L2 (1–10), class reweighting on/off. **Selected:** 220 trees, depth 2, learning rate 0.1, min child weight 15, subsample 0.8, L2 5, no reweighting (leavers are 47.5% of rows, so imbalance is mild).
- **Lift on `test.csv`** (baseline → tuned): PR-AUC 0.8182 → 0.8426 (+0.0243, 95% bootstrap interval 0.0206 to 0.0283); ROC-AUC 0.8324 → 0.8533; recall 86.9% → 91.0%; precision 65.5% → 65.1%; F1 74.7% → 75.9%.
- **Threshold 0.311 (flags 66% of employees):** highest recall subject to at least 65% out-of-fold precision, with a safety margin on that precision.
- **Business rationale:** each flagged person costs one outreach conversation; each leaver reached is worth V conversations. The threshold is essentially cost-optimal at V of about 3 (for example a one-in-three retention rate and a departure worth nine conversations). At V of 2 or less it over-flags (about 0.49 is better); at 5 to 10, flagging more pays. HR's real costs and capacity decide, so the scored file keeps the raw probability for re-thresholding.
- **Caveats:** tuned test precision clears 65% by only about 0.1 points. The safety margin was raised (z from 1.645 to 3) after an earlier 64.6% test result and run once; this is disclosed. The threshold and ablations reuse CV after the search, so they are not nested-CV unbiased.
- **Explainability and fairness:** top drivers are Marital Status, Job Level and Work-Life Balance, and Gender ranks 7th. Review subgroup outcomes before any use; `--exclude-features` removes inputs at a cost of about 0.06 average precision.

**Drift design**

- **Metrics:** KS test for numeric features and chi-square for categorical and ordinal ones, each alongside PSI for magnitude. Everything is label-free, with bins fitted on `train.csv` only.
- **Thresholds:** PSI of 0.10 or more is a warning and 0.25 or more is critical (standard conventions). An alert fires only if the test is also significant (Bonferroni 0.01 / 22 features), which avoids p-value over-sensitivity on large batches and PSI noise on small ones.
- **Demonstrated:** untouched `test.csv` vs `train.csv` gives 22 of 22 OK. A copy with income × 1.5 and Work-Life Balance set to Poor flags exactly those two as critical.
- **Warning means:** log it, watch the next month, tell the data owner.
- **Critical means a pipeline data check, not retraining:** quarantine the batch and look for schema changes, missingness, unit or currency changes, category recoding and upstream job changes before using the scores.
- **Retrain only when** the shift persists across months and matured outcomes (60 to 90 days) show worse precision, recall or calibration. Then evaluate a challenger on a temporal holdout with human approval. Input drift alone does not show the model has degraded.

## 3. Production GCP MLOps and cross-cloud architecture (proposed design, not deployed)

**Build and release**
- **CI/CD:** GitHub Actions (or Cloud Build) runs unit tests, the synthetic-data train and score smoke test, and the Docker build on every push. GitHub authenticates to GCP with Workload Identity Federation, so there are no service-account keys in the repository.
- **Artifact Registry:** images are tagged with the commit SHA, vulnerability-scanned, and deployed by digest. Promotion to production needs a reviewer's approval.
- **Model lineage:** each trained model (`model.joblib`, `metrics.json`, threshold) is stored in GCS and registered in the Vertex AI Model Registry with an alias (`champion`, `challenger`), so a rollback is an alias change.

**Monthly batch run**
- **Trigger:** Cloud Scheduler starts a Cloud Run Job on a monthly schedule. The job is the container in this repository, configured through `BATCH_INPUT`, `BATCH_OUTPUT` and `MODEL_PATH`.
- **Storage:** HR extracts arrive in a GCS bucket with a monthly prefix (CMEK, uniform access, object lifecycle). The job reads from and writes to GCS through a volume mount, and it exits non-zero on bad input so the scheduler shows a failed run.
- **Order:** validate the batch, run the drift check, score, compute SHAP drivers, then load to BigQuery. A critical drift alert stops the job before scoring.
- **Training:** a Vertex AI custom job or pipeline retrains only on approval, never automatically.
- **Secrets and identity:** a dedicated least-privilege service account per job. Secret Manager holds the pseudonymisation key and any Fabric credentials, injected at run time.

**BigQuery (partitioned and clustered, behind guardrails)**
- **`predictions`:** partitioned by `score_month`, clustered by `employee_key` and `high_risk_flag`; columns for `model_version`, `attrition_probability`, `high_risk_flag` and `threshold`.
- **`shap_drivers`:** the top 3 drivers for each high-risk employee only, partitioned by `score_month`, clustered by `employee_key` and `feature`. This is bounded in size. It stores bucketed values, not raw income.
- **`drift_reports` and `outcomes`:** monthly drift results, and the actual exits that arrive later.
- **Cost guardrails:** partition filters are required, queries have a maximum bytes billed, tables carry expiry, there are budget alerts, and Power BI reads small materialised aggregates rather than raw tables.
- **HR PII guardrails:**
  - `employee_key` is a keyed hash, with the mapping in a separate restricted dataset.
  - Policy tags provide column-level security on scores and drivers.
  - Row-level access follows each HR partner's scope.
  - Fabric sees only authorised views with small groups suppressed.
  - Gender and Marital Status are never shown as employee-level drivers.
  - Add audit logs, a DLP scan, and VPC Service Controls around the datasets.

**Microsoft Fabric / Power BI**
- Use the BigQuery connector with a service principal. Import aggregated authorised views on a refresh schedule, with Power BI row-level security on top.
- This keeps cross-cloud egress and BigQuery scan costs low. Check data residency before connecting.

**Concept drift once outcomes arrive (60–90 days)**
- **Two separate monitors:** input drift is label-free and runs every month. Concept drift is delayed and needs labels.
- **Label join:** join matured voluntary exits to each month's stored prediction snapshot. Evaluate only cohorts whose horizon has fully elapsed, and treat open cases as censored.
- **What to measure:** PR-AUC, precision and recall at the threshold, calibration, and segment disparities, each against the training baseline with a confidence interval.
- **Triggers:** precision or PR-AUC below the agreed floor for two consecutive cohorts, or a calibration shift.
- **Response, in order:** check the data and pipeline, recalibrate or re-threshold, train a challenger on a rolling window, shadow-score it for one or two cycles, evaluate it on a temporal holdout, and promote by alias only with human approval.

## 4. Future enhancements and V2 roadmap

**Limits of this static dataset**
- **No time dimension:** there are no dates or exit times, so no temporal split and no defined prediction horizon. Random CV overstates how well it generalises.
- **Unrealistic base rate:** 47.5% of rows are leavers, against typical annual voluntary turnover of roughly 10–20%. PR-AUC and the precision floor won't transfer.
- **Ambiguous label:** there is no voluntary versus involuntary split. Fields such as satisfaction may be recorded at or after exit, which is a leakage risk.
- **Looks synthetic and near-additive:** a depth-2 model wins, and the engineered interactions add nothing to it. Real data would be richer.
- **Sensitive attributes dominate:** Marital Status is the top driver and Gender ranks 7th, a fairness and legal risk.
- **No intervention data:** there is no way to know whom outreach helps. It is also one employer, with no manager, team or market context.

**Top 5 V2 priorities**
1. **Longitudinal data and temporal validation:** monthly snapshots, pulse surveys, tenure and manager-change events, and a defined 90-day voluntary-exit label. Use rolling-origin backtests and trend features, such as falling satisfaction or rising overtime.
2. **Probability calibration and capacity-based thresholds:** isotonic or Platt calibration on a temporal holdout, with calibration monitored monthly. Set thresholds from HR's outreach capacity and cost ratio, not a fixed precision floor.
3. **Uplift and saveability modelling:** run a randomised outreach pilot and model who is persuadable. A high score does not show an employee can be retained.
4. **Automated CI quality gates and champion/challenger governance:**
   - Training and serving feature-parity tests on a golden file, schema contracts, and drift unit tests.
   - A subgroup-fairness gate.
   - Shadow scoring, temporal backtests, model cards, human approval and rollback.
5. **AI-assisted explanations:** a Gemini model on Vertex AI turns the SHAP driver output into plain-language summaries for HR partners.
   - Ground the text strictly in the SHAP JSON.
   - Exclude sensitive attributes and send only pseudonymised, aggregated inputs inside the VPC.
   - Require human review and check faithfulness before release.
   - Consented survey-comment NLP is an optional later signal.
