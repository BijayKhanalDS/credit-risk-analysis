# Credit Risk: from Exploratory Analysis to an Approval Policy

Which loan applications should a lender approve? This project starts from an earlier exploratory analysis of the same data ([credit-EDA-assignment](https://github.com/bijaykhanalDS123/credit-eda-assignment-)) and turns it into a decision rule that can be measured in money.

1. **SQL segment analysis** (DuckDB, run directly on the CSV files): rates of payment difficulty by income type, education, age band, loan size relative to income, and the client's history of previous applications. Uses CTEs, joins, `NTILE` and `ROW_NUMBER` window functions.
2. **Models**: an interpretable logistic regression scorecard and a gradient-boosting model, evaluated once on a held-out test set. ROC-AUC, Gini and PR-AUC are reported with paired bootstrap confidence intervals.
3. **Calibration**: the predicted probabilities are checked and, if needed, recalibrated. Whether to recalibrate is decided by cross-validation on the validation set, never on the test set.
4. **Approval policy by expected profit**: approving earns the interest margin if the client repays and loses the unrecovered share of the loan if not. This gives a break-even probability, `RATE / (RATE + LGD)`, below which approving pays. The model rule is compared with approving everyone and with a rule built from the segment analysis alone, with bootstrap intervals and a sensitivity analysis over the business assumptions.
5. **Fairness check**: gender is not used as a feature (EU rules do not allow gender-based credit decisions), and the policy's approval rates are compared by gender, including among clients who repaid.

The notebook ends with a recommendation written from the computed numbers.

## Results (full run on Kaggle: 307,511 applications, 1.67 million previous applications)

**Segment analysis (SQL).** 8.1% of applicants had payment difficulties. Risk falls steadily with age (12.3% under 25, 5.2% at 55+) and education (10.9% lower secondary, 5.4% higher education). It is highest for working applicants (9.6%) and lowest for pensioners (5.4%). An applicant's history is a strong signal: clients refused in at least half of their previous applications had a 14.2% rate, against 7.1% for those never refused. Loan size relative to income was **not** monotonic: the top fifth had the *lowest* rate (7.3%), so the common assumption that bigger loans mean more risk does not hold in this data.

**Models (test set, 61,503 applications).**

| Model | ROC-AUC (95% CI) | Gini | PR-AUC |
|---|---|---|---|
| Logistic regression scorecard | 0.742 (0.736–0.750) | 0.484 | 0.225 |
| Gradient boosting | **0.749** (0.742–0.756) | **0.498** | 0.234 |

Gradient boosting is better by 0.007 AUC (95% CI +0.004 to +0.010): real, but small. The scorecard is the more explainable option at almost the same accuracy. The probabilities were already well calibrated: 4,957 predicted vs 4,965 actual cases of payment difficulty.

**Approval policy (interest margin 10%, 60% of the loan lost on default; break-even risk 14.3%).**

| Policy | Approval rate | Difficulties among approved | Profit gain vs approving everyone (95% CI) |
|---|---|---|---|
| Segment rule from the SQL analysis | 99.4% | 8.0% | −0.9m (−6.1 to +3.8m) |
| **Model, break-even rule** | 85.5% | 5.4% | **+301m (+271 to +334m)** |
| Model, threshold tuned on validation | 83.0% | 5.2% | +306m (+272 to +340m) |

Rejecting the riskiest 14.5% of applicants cuts the rate of difficulties among approved loans from 8.1% to 5.4% and adds about 301m currency units (+17%). The segment rule barely changes anything: almost no segment is riskier than break-even on average, which is why individual scores are needed. The simple break-even rule does as well as a tuned threshold, as theory predicts for calibrated probabilities. The model rule beats the segment rule in all 9 combinations of interest margin (5–15%) and loss rate (40–80%).

**Fairness check.** Gender is not a model input, yet the rule approves men less often than women: 82.0% vs 87.4% overall, and **85.1% vs 89.4% among clients who repaid**. Part of the gap reflects a real difference in observed risk (10.1% vs 7.0%), but the gap among repayers means good male customers are turned down more often. A lender would need to investigate which features carry this effect and decide, with compliance, whether it is acceptable. That is reported here rather than hidden.


## Running it

On Kaggle: import `credit_risk_analysis.ipynb`, attach a dataset that contains `application_data.csv` and `previous_application.csv` (the "loan defaulter" / credit EDA case study data), turn Internet on (for `pip install duckdb`) and run all. Locally: put the two CSV files in `data/`, then `pip install duckdb scikit-learn pandas matplotlib` and run the notebook.

Python, SQL (DuckDB), pandas, scikit-learn, matplotlib.

## Limitations

- `TARGET` marks payment difficulties on early instalments, not necessarily a full default, so losses may be overstated.
- The interest margin and loss-given-default are assumptions; a real lender would use its own pricing and recovery data.
- Real lending only observes outcomes for approved applicants (reject inference), which this dataset cannot address.
- One time period: calibration and performance would need monitoring after deployment.
