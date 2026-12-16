# Predicting next-month credit defaults

How well do six months of bills, payments and repayment status distinguish accounts that default the next month? How much can defaults cluster even if the individual probabilities stay the same?

The study uses **30,000 accounts** from Taiwan in 2005. Gradient-boosted trees ranked defaults better than logistic regression on the held-out group. A separate calibration step had little effect on the Brier score.

![Precision and recall, probability calibration and simulated default counts](results/default_risk.png)

## Held-out performance

Of 6,000 test records, 1,328 had a recorded default (22.13%). The horizontal dashed line on the precision–recall chart marks that base rate. Higher ROC AUC and average precision indicate better ranking. Lower Brier score and log loss indicate better probability estimates.

| Model | ROC AUC | Average precision | Brier score | Log loss |
| --- | ---: | ---: | ---: | ---: |
| Training base rate | 0.500 | 0.221 | 0.172345 | 0.52859 |
| Logistic regression | 0.769 | 0.521 | 0.137935 | 0.44106 |
| Gradient-boosted trees | 0.789 | 0.551 | 0.134443 | 0.42636 |
| Trees with sigmoid calibration | 0.789 | 0.551 | 0.134439 | 0.42634 |

[Full metrics](results/metrics.csv) · [Observed rates by predicted risk decile](results/calibration.csv)

## What happens when defaults move together?

The calibrated probabilities imply **1,339 expected defaults**. I held them fixed and simulated 10,000 outcomes under each of two assumptions. With independent outcomes, the 99th percentile was **1,405 defaults**. With a common factor and 10% latent correlation, it rose to **2,580**.

For each account, a default occurs when a standard normal variable falls below the normal quantile of its predicted probability. The variable combines one shock shared by the entire cohort and one account-specific shock, weighted by the square roots of ρ and 1 − ρ. This preserves each marginal probability. Both scenarios reuse the same random draws.

The 10% parameter is an illustrative correlation between latent variables. Correlation between binary outcomes will differ. One observed month cannot establish this dependence parameter. These [scenarios](results/scenarios.csv) measure default counts only. Dollar losses would require exposure and recovery data.

## How the experiment is split

* [cohort.py](cohort.py) checks the archive checksum and builds 24 features from the credit limit and six months of payment history. Recent utilization, months late, maximum delay, balance change and mean payment relative to limit supplement 19 source fields. ID, age, sex, marital status and education are excluded.
* Identical financial profiles stay in the same group. A seeded, stratified group split gives 17,998 training records, 6,002 calibration records and 6,000 test records. All three groups cover the same time period.
* [models.py](models.py) fits preprocessing and both classifiers only on training rows. Logistic regression uses one-hot repayment codes and standardized continuous variables. Histogram gradient boosting uses 120 rounds. A sigmoid is fitted on calibration-set log odds. The test set supplies the reported metrics.
* [scenarios.py](scenarios.py) draws correlated outcomes in batches. [report.py](report.py) writes aggregate outputs only.

The source reflects one market and one historical reporting period. A random holdout cannot establish future performance, and excluding demographic fields does not establish fairness. This is a historical modeling exercise with no lending decisions or approval thresholds.

## Reproduce

Use Python 3.12. The first run downloads the UCI workbook archive into a local ignored cache. The tests run offline.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python report.py
```

**Source** — I-Cheng Yeh (2009), [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Features, sample splits, summary statistics and scenarios are derived here. The raw workbook and individual predictions are excluded from this repository.
