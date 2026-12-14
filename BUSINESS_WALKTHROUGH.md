# Employee attrition: business and assessment walkthrough

## 1. Business problem and decision

Employees leaving can disrupt service and teams and create replacement and training costs. The goal is to help HR understand attrition patterns and investigate where supportive retention efforts may be useful. This is a prototype based on a public, static dataset, not evidence about our company's employees.

**Suggested opening:** "We built a batch prototype that estimates which employee records resemble historical leavers, explains the patterns the model uses, and checks whether incoming data has changed. It supports human review; it does not tell us why someone will leave or which intervention will work."

Discuss with HR before use:

- What departure type and future prediction window matter: voluntary departures in the next 90 days, for example? This dataset does not establish such a horizon.
- What are the real costs of turnover and outreach, and how many voluntary conversations can HR support each month?
- What data are current, lawfully usable and available before prediction? Who can see scores and for how long?
- What does success mean: lower voluntary attrition, employee experience, fair outcomes, or cost savings? Agree on measures and a baseline.

## 2. What the prototype does

1. Prepare HR data and five proposed features, without using employee IDs to predict. Preprocessing is fitted within training folds, then saved with the model.
2. Compare a logistic-regression baseline with a tuned XGBoost model. Choose a threshold using training cross-validation; evaluate once on the separate supplied test split.
3. Generate global and individual SHAP explanations and compare incoming data distributions with the training reference using PSI.
4. Score a CSV in batch. The output contains employee ID, model score and a high-risk flag. No API or cloud account is required.

The score is not yet a validated probability for a real workforce: calibration and a time-based validation are needed. An explanation describes the model's associations, not causes or a recommended action.

## 3. Results and business interpretation

On the supplied test set of 14,900 records:

| Metric | Baseline | Tuned XGBoost |
|---|---:|---:|
| Average precision (PR-AUC) | 0.8182 | 0.8426 |
| ROC-AUC | 0.8324 | 0.8533 |
| Precision | 65.5% | 65.1% |
| Recall | 86.9% | 91.0% |
| F1 | 74.7% | 75.9% |
| Employees flagged | 62.6% | 66.0% |

The tuned model ranks leavers better by average precision (a gain of 0.0243, 95% bootstrap interval 0.0206 to 0.0283) and catches more of the recorded leavers at the chosen threshold, but it flags more employees and has slightly lower precision than the baseline. The threshold was selected on training folds, with a safety margin, to seek at least 65% precision while maximizing recall; both models' test precision (65.5% and 65.1%) meets that target, the tuned model only narrowly. It is an illustrative trade-off, not an agreed cost model.

In the test set, about 47% of records are labeled as leavers. Per 1,000 similar test records, approximately 660 would be flagged; of those, about 430 were labeled leavers and 230 were labeled stayers. About 42 labeled leavers would not be flagged. These are rounded retrospective test illustrations, **not a forecast**, evidence of preventable departures or an estimate of savings. A different workforce or departure rate can change results substantially.

**Why this threshold: outreach cost versus missed attrition.** Treat each outreach conversation as one unit of cost, and a leaver who is reached as worth some number of those units (the chance a conversation retains the person times what a departure costs). The chosen cut-off is close to the cheapest option when a reached leaver is worth about three conversations, for example when one conversation in three retains the person and a departure costs about nine conversations' worth of effort. If HR believes a reached leaver is worth two conversations or fewer, this threshold flags too many people (at two, a stricter cut-off flagging about half the workforce is better); if it is worth five to ten, flagging even more is justified. The right setting therefore depends on HR's real costs and capacity, which this prototype does not have; the full sensitivity table is in [docs/EVIDENCE.md](docs/EVIDENCE.md).

**Business decision:** Do not roll out this threshold as-is: the workload is large and the precision target is met only narrowly. Agree on outreach capacity and costs, then compare alternative thresholds on fresh, time-based data. Even a high-risk score does not establish that an employee wants help or can be retained.

## 4. Feature hypotheses and explanations

| Proposed feature | Business hypothesis | Did the data support it? | Did it improve validation (boosted model)? |
|---|---|---|---|
| Tenure divided by promotions + 1 | Fewer promotions relative to tenure might indicate limited progression. | No: attrition was slightly lower, not higher, where the ratio was high. | No (average precision change about −0.00008). This is not actual time since last promotion. |
| Income divided by job-level code | Pay relative to level might signal compensation concerns. | No: attrition rose with pay-per-level, and the feature mostly mirrors job level. | No (about −0.00004); this is not a market-pay benchmark. |
| Overtime combined with low/medium satisfaction | The combination might be associated with strain. | Yes, modestly: 52.0% left versus 47.1%. | No (about −0.00005); it is not a burnout diagnosis. |
| Tenure of at most two years | Early tenure might be associated with onboarding friction. | Yes, modestly: 53.2% left versus 47.0%. | No (0.00000). |
| Income divided by median income of the same role and level | Being paid below peers might signal unfair pay. | Inconclusive: about a 1-point attrition gap. | No (about −0.00003). Peer medians are learned from training rows only. |

None of the five features improves the tuned boosted model: a feature counted as an improvement only if it gained at least 0.001 average precision and won every CV fold. They do improve the simpler, interpretable logistic baseline, which cannot form ratios or interactions on its own: all five together add about +0.0012 average precision, in every fold of two different CV splits (8 of 8). Individually, tenure-per-promotion and pay-per-level give small but consistent gains for that model (about +0.0006 and +0.0005); the other three add nothing reliable. The gain is small in absolute terms, so treat it as evidence of some real signal for linear models, not a large business lift. Two hypotheses are directionally supported but weak, two are contradicted by the data, and one shows no signal; the same CV folds were used after hyperparameter selection, so estimates are not nested-CV unbiased.

Global SHAP ranked marital status, job level, work-life balance, remote work and distance from home highest in this run; gender ranked seventh. This does **not** show that changing these attributes changes attrition. Sensitive attributes and their proxies raise substantial fairness, privacy and legal concerns. Review their use, assess subgroup outcomes and proxy effects, and restrict access before considering a real pilot. Use local explanations only in an authorized setting; do not expose employee-level outputs in a public presentation.

## 5. Drift and operational response

The drift check compares incoming feature distributions with the training reference before departure labels arrive. Numeric features use a Kolmogorov–Smirnov test and categorical or ordinal features a chi-square test, each alongside the Population Stability Index (PSI). Severity comes from PSI (warning at >= 0.10, critical at >= 0.25, starting heuristics rather than universal thresholds), and an alert fires only when the statistical test also confirms the shift, with a correction for testing 22 features at once.

- Unchanged test data: no critical or warning alerts in this run.
- Demonstration: multiplying income by 1.5 and setting work-life balance to Poor flagged both as critical. This is an artificial stress test, not a predicted business event.
- Response: quarantine a critical batch, check schema, missingness, upstream changes and population mix; investigate persistent material change and delayed performance before deciding whether retraining is justified.
- After outcomes mature, monitor precision, recall, calibration and subgroup disparities. Input drift alone cannot establish concept drift or a decline in business value.

## 6. Proposed business actions and V2

Investigate themes using voluntary employee feedback, exit interviews and appropriately aggregated HR analysis. Potential actions include reviewing workload, career progression and flexibility; validate needs with employees rather than assuming a model explanation is the cause. Evaluate any targeted intervention with a properly designed pilot, a suitable comparison group and privacy and fairness oversight.

Priorities before production:

1. Define the outcome and prediction horizon; obtain time-stamped data and perform a temporal holdout.
2. Agree on capacity and costs; measure calibration, threshold trade-offs and subgroup outcomes.
3. Assess intervention effectiveness, ideally through an ethical randomized pilot; high risk is not the same as preventable attrition.
4. Add schema, feature-parity and monitoring checks, with ownership, approval and rollback.
5. Establish governance for employee data, champion/challenger models and restricted access.

The proposed production flow is GitHub Actions or Cloud Build -> Artifact Registry -> Cloud Run Jobs or Vertex AI -> governed BigQuery tables -> authorized Power BI/Fabric views. See the README for privacy, cost and delayed-label considerations. This architecture is a proposal, not a deployed system.

## 7. Live walkthrough

1. Open the README, describe the business decision and explain that the data are a static public split.
2. Show feature definitions in `src/features.py` and training/threshold choices in `src/train.py`. Explain fold-safe preprocessing.
3. Show `artifacts/metrics.json`, `artifacts/global_shap.csv` and the two drift reports; discuss the narrow precision margin, workload, weak ablations and fairness caveats.
4. Run batch scoring using the README command and show only the output column names or synthetic rows. Do not disclose employee-level data or local explanations unnecessarily.
5. If Docker is available, run the documented build and container command. **Docker and GitHub Actions have not yet been verified in this environment.** Otherwise show the Python batch run and disclose that limitation.
6. Close with the proposed pilot, governance and V2 roadmap. Be ready to explain your choices in your own words.

The assessment requests a public GitHub repository link, but raw data and generated employee-level outputs must not be published. Train the model locally after obtaining the dataset; the repository excludes data and artifacts.
