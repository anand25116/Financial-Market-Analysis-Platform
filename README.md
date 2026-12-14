# Lending Club credit-risk pipeline

A data pipeline and default model for 1.35 million real Lending Club loans (2007 to 2018).
The raw file is landed month by month, built into a tested DuckDB warehouse with dbt, and
used to train a default model that is judged the way a lender would use it: trained on the
past and scored on loans issued later.

```mermaid
flowchart LR
    Z[Zenodo CSV<br/>1.35M loans] -->|pipeline.ingest| B[bronze/<br/>issue_month=YYYY-MM<br/>+ load log]
    B -->|dbt| S[stg_loans<br/>clean + flag]
    S --> F[fct_loans<br/>incremental by month]
    F --> V[vintage_performance]
    F --> M[model_features<br/>train / valid / test by date]
    M -->|model.train| A[model.joblib<br/>reports/model.json]
    A -->|model.policy| P[reports/policy.json]
    A -->|monitor.drift| D[reports/drift.json]
    A -->|model.score| C[score new applications<br/>behind a data contract]
```

## What it does

| Stage | What happens | Checked by |
|---|---|---|
| Land | `pipeline/ingest.py` writes one parquet partition per issue month, atomically, and appends the file hash, row count and month range to `bronze/_loads.jsonl`. | load log |
| Warehouse | dbt models in `dbt/`. `fct_loans` is incremental: when a month is re-landed, only that month is deleted and rebuilt. | 32 dbt nodes (models and tests): unique and not-null keys, accepted values, ranges, bronze-to-warehouse reconciliation per month, no missing months, staging drops nothing, a strict out-of-time split |
| Replay | `pipeline/replay.py` loads the book quarter by quarter, runs `dbt build` after every load, then re-lands an old month and asserts nothing changed. | `make replay`, runs in CI |
| Model | Logistic regression and gradient boosting, trained on 2007 to 2014, chosen on 2015, tested on 2016 to 2018. | `reports/model.json` |
| Score | `python -m model.score in.csv out.csv` validates every row against a contract and reports every problem before scoring anything. The Python cleaning is tested row for row against the dbt cleaning. | `tests/test_contract.py` |
| Report | Approval-rate curves against random and FICO-only rules, and quarterly PSI drift with predicted against actual default rate. | `reports/policy.json`, `reports/drift.json` |

## Results

The test set is every loan issued in 2016 to 2018 (518,334 loans, 22.4% defaulted). Nothing
from those years was used to fit, choose or calibrate the model.

| Model | Test AUC | KS | Brier | Mean predicted |
|---|---|---|---|---|
| Logistic regression | 0.669 | 0.242 | 0.167 | 16.9% |
| Gradient boosting | 0.670 | 0.243 | 0.166 | 16.9% |
| Gradient boosting, recalibrated on 2015 (final) | 0.670 | 0.243 | 0.164 | 19.0% |

Grade and interest rate are left out on purpose. They are Lending Club's own risk
assessment, so a model that uses them mostly copies the answer.

**What a lender gets from it.** Approving the 70% of applicants the model rates safest cuts
the default rate from 22.4% to 16.9% and avoids 47% of all defaults. Approving the top 70% by
FICO alone gets to 19.7% and avoids 38%.

| Approve | Model default rate | FICO-only default rate | Defaults avoided (model) |
|---|---|---|---|
| 50% | 14.0% | 17.4% | 69% |
| 70% | 16.9% | 19.7% | 47% |
| 90% | 20.1% | 21.6% | 19% |

### Before and after

The original version of this project trained a random forest with SMOTE on a random 80/20
split, fitted its scaler on every loan, used issue year and month as features, and evaluated
on a synthetic file whose labels came from a hand-written rule. `model/original_method.py`
re-runs that recipe on the same data and scores it both ways.

| | AUC | Mean predicted | Actual default rate |
|---|---|---|---|
| Original recipe, random 80/20 split | 0.651 | 46.3% | 20.0% |
| Original recipe, trained on 2007 to 2014, scored on 2016 to 2018 | 0.641 | 46.5% | 22.4% |
| This pipeline, same out-of-time test | 0.670 | 19.0% | 22.4% |

The original recipe loses about a point of AUC once it has to predict the future instead of
a random sample of the past, and its probabilities are unusable: SMOTE trains it on a
50/50 world, so it says the average loan has a 46% chance of default when the real rate is
20 to 22%. The rebuilt model ranks better on the harder test and its probabilities are
within a few points of what happened.

## What the data taught us

- **The drift that mattered was in the outcome, not the inputs.** Every feature stayed
  under 0.1 PSI through 2016 and 2017, yet from 2016 Q2 to 2017 Q3 loans defaulted 4 to 6.5
  points more often than the model expected (25.3% against 19.8% in 2016 Q2). A monitor that only watched inputs would
  have stayed green. `reports/drift.json` tracks predicted against actual rate per quarter
  for that reason.
- **Recent vintages look safer than they are.** The file only keeps loans that finished.
  A 2018 loan can only be finished by paying off early or by defaulting early, so the
  observed default rate falls to 2.4% for 2018 Q4. Those quarters are reported, not trusted.
- **DTI has sentinels.** 533 loans have a debt-to-income above 100, and 38 of them are exactly 999.
  Staging turns them into null with a `dti_unknown` flag instead of dropping them. All of
  them were issued in 2015 or later, so the flag never appears in the training years.
- **Employment length has a hidden unknown.** 78,188 loans say `NI`. The original code read
  that as 0 years; here it is null with its own flag, which carries real signal.
- **One column is constant.** `experience_c` is 1 for every loan and is dropped.

## Run it

Python 3.13.

```bash
pip install -r requirements.txt
make all        # download (168 MB), land, dbt build with every test, train, report
make replay     # the whole pipeline on the 2% sample in tests/fixtures, quarter by quarter
make test       # unit, parity and end-to-end tests on the same sample
make original   # re-run the original recipe for the comparison above (slow)
```

`make rebuild` rebuilds every month from scratch after a change to the SQL.
`CREDIT_DATA_DIR` and `CREDIT_REPORTS_DIR` move the data and reports.

CI runs `make replay` and `make test` on every pull request. A monthly workflow
downloads the full file again, rebuilds everything and uploads the reports.

## Layout

```
pipeline/   landing, replay, test-fixture cutter
dbt/        staging, marts and data tests
model/      features, training, contract and batch scoring, policy curves, original recipe
monitor/    drift
reports/    the JSON results quoted above
tests/      pytest suite and a 2% sample of the real loans
original/   the first version of this project, kept for comparison
```

## Limits

- No grade, interest rate or anything known only after the loan was issued.
- Finished loans only, so the latest vintages are biased toward early outcomes.
- The 2015 recalibration closes some of the gap to 2016 to 2018 default rates but not all
  of it; the model still under-predicts by about 3.5 points on the test years.

## Data

Lending Club loan data prepared by Ariza-Garzón, Sanz-Guerrero and Arroyo (Universidad
Complutense de Madrid), published on [Zenodo](https://zenodo.org/records/11295916) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Default is 1 for charged-off or
defaulted loans and 0 for fully paid ones.

- Sanz-Guerrero, M. and Arroyo, J. (2024). Credit Risk Meets Large Language Models.
  [arXiv:2401.16458](https://arxiv.org/abs/2401.16458)
- Ariza-Garzón, M. J., Arroyo, J., Caparrini, A. and Segovia-Vargas, M. J. (2020).
  Explainable and Accurate Machine Learning Models for Credit Risk in Peer-to-Peer Lending.
  IEEE Access 8, 64873 to 64890.
