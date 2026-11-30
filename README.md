# Credit Risk: from Exploratory Analysis to an Approval Policy

Which loan applications should a lender approve? This project starts from an earlier exploratory analysis of the same data ([credit-EDA-assignment](https://github.com/bijaykhanalDS123/credit-eda-assignment-)) and turns it into a decision rule that can be measured in money.

1. **SQL segment analysis** (DuckDB, run directly on the CSV files): rates of payment difficulty by income type, education, age band, loan size relative to income, and the client's history of previous applications. Uses CTEs, joins, `NTILE` and `ROW_NUMBER` window functions.
2. **Models**: an interpretable logistic regression scorecard and a gradient-boosting model, evaluated once on a held-out test set. ROC-AUC, Gini and PR-AUC are reported with paired bootstrap confidence intervals.
3. **Calibration**: the predicted probabilities are checked and, if needed, recalibrated. Whether to recalibrate is decided by cross-validation on the validation set, never on the test set.
4. **Approval policy by expected profit**: approving earns the interest margin if the client repays and loses the unrecovered share of the loan if not. This gives a break-even probability, `RATE / (RATE + LGD)`, below which approving pays. The model rule is compared with approving everyone and with a rule built from the segment analysis alone, with bootstrap intervals and a sensitivity analysis over the business assumptions.
5. **Fairness check**: gender is not used as a feature (EU rules do not allow gender-based credit decisions), and the policy's approval rates are compared by gender, including among clients who repaid.
6. **Knowing when to ask (metacognition)**: a small bootstrap ensemble gives each applicant an uncertainty estimate. When the model is unsure which side of break-even an applicant falls on, it refers the case to a human underwriter instead of deciding. A streaming version adjusts its own caution from how often its decisions on referred cases turn out right.

The notebook ends with a recommendation written from the computed numbers.

## Results (full run on Kaggle: 307,511 applications, 1.67 million previous applications)

**Segment analysis (SQL).** 8.1% of applicants had payment difficulties. Risk falls steadily with age (12.3% under 25, 5.2% at 55+) and education (10.9% lower secondary, 5.4% higher education). It is highest for working applicants (9.6%) and lowest for pensioners (5.4%). An applicant's history is a strong signal: clients refused in at least half of their previous applications had a 14.2% rate, against 7.1% for those never refused. Loan size relative to income was **not** monotonic: the top fifth had the *lowest* rate (7.3%), so the common assumption that bigger loans mean more risk does not hold in this data.

**Models (test set, 61,503 applications).**

| Model | ROC-AUC (95% CI) | Gini | PR-AUC |
|---|---|---|---|
| Logistic regression scorecard | 0.747 (0.739–0.753) | 0.493 | 0.225 |
| Gradient boosting | **0.754** (0.747–0.760) | **0.507** | 0.232 |

Gradient boosting is better by 0.007 AUC (95% CI +0.005 to +0.010): real, but small. The scorecard is the more explainable option at almost the same accuracy. The probabilities were already well calibrated: 4,962 predicted vs 4,965 actual cases of payment difficulty.

**Approval policy (interest margin 10%, 60% of the loan lost on default; break-even risk 14.3%).**

| Policy | Approval rate | Difficulties among approved | Profit gain vs approving everyone (95% CI) |
|---|---|---|---|
| Segment rule from the SQL analysis | 100.0% | 8.1% | +0.3m (−0.2 to +1.0m) |
| **Model, break-even rule** | 85.8% | 5.5% | **+273m (+243 to +305m)** |
| Model, threshold tuned on validation | 84.4% | 5.4% | +270m (+239 to +302m) |

Rejecting the riskiest 14.2% of applicants cuts the rate of difficulties among approved loans from 8.1% to 5.5% and adds about 273m currency units (+15%). The segment rule barely changes anything: almost no segment is riskier than break-even on average, which is why individual scores are needed. The simple break-even rule does as well as a threshold tuned on validation data, as theory predicts for calibrated probabilities. The model rule beats the segment rule in all 9 combinations of interest margin (5–15%) and loss rate (40–80%).

**Fairness check.** Gender is not a model input, yet the rule approves men less often than women: 81.9% vs 87.9% overall, and **85.0% vs 89.9% among clients who repaid**. Part of the gap reflects a real difference in observed risk (10.1% vs 7.0%), but the gap among repayers means good male customers are turned down more often. A lender would need to investigate which features carry this effect and decide, with compliance, whether it is acceptable. That is reported here rather than hidden.

**Knowing when to ask.** Five gradient-boosting models trained on bootstrap resamples give each applicant a spread of predictions (median standard deviation 0.011, 90th percentile 0.040). An application is referred to an underwriter when `p ± k·σ` crosses the break-even line. The underwriter is assumed to be right 75% of the time and to cost 2,000 per case; `k` is chosen on validation data (k = 6).

- **The uncertainty signal is real.** On the cases it refers, the model's own decision would have been right only 69.6% of the time, against 95.9% on the cases it decides itself. It refers the cases where it is weakest.
- **Referral pays under these assumptions.** Referring 43.4% of applications raises expected profit from 2,041m to 2,300m: **+259m (95% CI +234 to +286m)** over the model deciding everything.
- **But it depends on the underwriter.** With 60%-accurate underwriters the gain shrinks to +26–40m; with 60% accuracy and a 10,000 review cost the best choice is k = 0, i.e. never refer. With 90%-accurate underwriters the gain is +419–783m. The notebook shows the full grid.

| Streaming policy (test set in arrival order) | Profit (m) | Referred | Q1 | Q2 | Q3 | Q4 | Final k |
|---|---|---|---|---|---|---|---|
| Model decides everything | 2,040.6 | 0% | 0% | 0% | 0% | 0% | – |
| Fixed caution (k = 1) | 2,161.1 | 10.7% | 10.2% | 10.9% | 11.0% | 10.8% | 1.0 |
| Learning caution (starts at k = 1) | 2,270.0 | 46.5% | 32.8% | 50.8% | 51.3% | 51.2% | 8.0 |

The learning policy starts at k = 1 and, every 200 referrals, compares its own accuracy on referred cases with the underwriter's. Its accuracy stayed below the underwriter's, so it kept raising its caution. The referral rate settles at about 51% from the second quarter on and gets within 1.3% of the profit of the k chosen on validation data, without being told k. However, k ends pinned at the upper limit of 8, so the rule settles because of the cap rather than finding a balance point by itself.


## Running it

On Kaggle: import `credit_risk_analysis.ipynb`, attach a dataset that contains `application_data.csv` and `previous_application.csv` (the "loan defaulter" / credit EDA case study data), turn Internet on (for `pip install duckdb`) and run all. Locally: put the two CSV files in `data/`, then `pip install duckdb scikit-learn pandas matplotlib` and run the notebook.

Python, SQL (DuckDB), pandas, scikit-learn, matplotlib.

## Limitations

- `TARGET` marks payment difficulties on early instalments, not necessarily a full default, so losses may be overstated.
- The interest margin and loss-given-default are assumptions; a real lender would use its own pricing and recovery data.
- Real lending only observes outcomes for approved applicants (reject inference), which this dataset cannot address.
- The referral analysis assumes the outcome of a referred case is known, which real lending would only see for approved loans, and the underwriter's accuracy is an assumption, not a measurement.
- One time period: calibration and performance would need monitoring after deployment.
