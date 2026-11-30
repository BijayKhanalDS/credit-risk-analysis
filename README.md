# Credit Risk: from Exploratory Analysis to an Approval Policy

Which loan applications should a lender approve? This project starts from an earlier exploratory analysis of the same data ([credit-EDA-assignment](https://github.com/bijaykhanalDS123/credit-eda-assignment-)) and turns it into a decision rule that can be measured in money.

1. **SQL segment analysis** (DuckDB, run directly on the CSV files): rates of payment difficulty by income type, education, age band, loan size relative to income, and the client's history of previous applications. Uses CTEs, joins, `NTILE` and `ROW_NUMBER` window functions.
2. **Models**: an interpretable logistic regression scorecard and a gradient-boosting model, evaluated once on a held-out test set. ROC-AUC, Gini and PR-AUC are reported with paired bootstrap confidence intervals.
3. **Calibration**: the predicted probabilities are checked and, if needed, recalibrated. Whether to recalibrate is decided by cross-validation on the validation set, never on the test set.
4. **Approval policy by expected profit**: approving earns the interest margin if the client repays and loses the unrecovered share of the loan if not. This gives a break-even probability, `RATE / (RATE + LGD)`, below which approving pays. The model rule is compared with approving everyone and with a rule built from the segment analysis alone, with bootstrap intervals and a sensitivity analysis over the business assumptions.
5. **Fairness check**: gender is not used as a feature (EU rules do not allow gender-based credit decisions), and the policy's approval rates are compared by gender, including among clients who repaid.

The notebook ends with a recommendation written from the computed numbers.

<!-- Results from the full run go here. -->

## Running it

On Kaggle: import `credit_risk_analysis.ipynb`, attach a dataset that contains `application_data.csv` and `previous_application.csv` (the "loan defaulter" / credit EDA case study data), turn Internet on (for `pip install duckdb`) and run all. Locally: put the two CSV files in `data/`, then `pip install duckdb scikit-learn pandas matplotlib` and run the notebook.

Python, SQL (DuckDB), pandas, scikit-learn, matplotlib.

## Limitations

- `TARGET` marks payment difficulties on early instalments, not necessarily a full default, so losses may be overstated.
- The interest margin and loss-given-default are assumptions; a real lender would use its own pricing and recovery data.
- Real lending only observes outcomes for approved applicants (reject inference), which this dataset cannot address.
- One time period: calibration and performance would need monitoring after deployment.
