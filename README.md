# Mental-health risk from daily habits and sleep (CDC BRFSS 2025)

Can everyday habits (sleep, exercise, smoking, alcohol, diet) and basic demographics flag adults at risk of **frequent mental distress**? This project goes from the raw CDC survey file to a first, honestly evaluated classifier, in seven reproducible steps.

*Machine Learning course project, Faculty of Information Technologies (FIT), Džemal Bijedić University of Mostar, 2026. The notebooks and the reports are in Bosnian; this README is in English.*

## Results at a glance

| | |
|---|---|
| Raw data | 356,158 survey respondents × 283 variables (CDC BRFSS 2025) |
| Clean data | 260,563 complete records, 23 columns |
| Target | `rizik_mz` = 1 if 14+ bad mental-health days in the last 30 (CDC "frequent mental distress"): 14.1% of people |
| Split | 80/20, stratified, fixed seed: 208,450 train / 52,113 test (the test set is only used once, at the end) |
| Model | Logistic regression, standardised inputs, balanced class weights, 17 inputs (40 columns after one-hot encoding) |

Test-set results:

| Metric | Value | Meaning |
|---|---|---|
| ROC-AUC | **0.797** | how well the model ranks at-risk people above others |
| Recall | **0.698** | share of at-risk people the model finds |
| Precision | **0.317** | share of flagged people who are really at risk |
| F1 | 0.436 | balance of precision and recall |
| Accuracy | 0.745 | (less informative: only 14% of people are positive) |

The model favours **recall** on purpose (balanced class weights): for a screening tool, missing an at-risk person is worse than a false alarm. The price is low precision, roughly 2 false alarms for every correct flag.

![Share of people at risk by average hours of sleep](reports/figures/risk_by_sleep_hours.png)

*Share of people with frequent mental distress by average nightly sleep (training set). People sleeping 7–9 hours (shaded, the recommended range) have the lowest risk, about 10%; very short and very long sleep are both associated with much higher risk. Labels are in Bosnian.*

![Largest logistic regression coefficients](reports/figures/logistic_regression_coefficients.png)

*Largest standardised coefficients (red = higher risk, blue = lower risk). Self-rated general health and physically bad days dominate; older age and more sleep are associated with lower risk.*

### Removing weakly correlated columns (step 6)

The 15 one-hot columns whose correlation with `rizik_mz` is below 0.05 on the training set were removed. They include alcohol, binge drinking, fruit, vegetables and several income, employment and marital-status categories; the weakest was 0.0026. The same logistic regression was then retrained on the remaining 25 columns:

| Metric | 40 columns | 25 columns |
|---|---|---|
| ROC-AUC | 0.797 | 0.795 |
| Recall | 0.698 | 0.696 |
| Precision | 0.317 | 0.315 |
| F1 | 0.436 | 0.434 |
| Accuracy | 0.745 | 0.744 |

The scores barely change, so the removed columns were not helping: the model is simpler with no real loss. With 200,000+ training rows the model can already give weak columns near-zero weight, so dropping them does not raise the score; the gain is simplicity.

![Correlation of each column with the target](reports/figures/feature_correlations.png)

*Absolute correlation of each column with `rizik_mz` on the training set; grey columns (below the 0.05 line) were removed. Labels are in Bosnian.*

### Changing the train/test ratio (step 7)

The same logistic regression on the same 25 columns was trained with four train/test ratios (stratified, same seed), and each ratio was repeated with 5 different seeds:

| Ratio | Train | Test | ROC-AUC (seed 42) | ROC-AUC, mean of 5 seeds (min–max) | F1 (seed 42) |
|---|---|---|---|---|---|
| 60/40 | 156,337 | 104,226 | 0.794 | 0.795 (0.794–0.797) | 0.431 |
| 70/30 | 182,394 | 78,169 | 0.793 | 0.796 (0.794–0.797) | 0.430 |
| 80/20 | 208,450 | 52,113 | 0.795 | 0.796 (0.794–0.798) | 0.431 |
| 90/10 | 234,506 | 26,057 | 0.797 | 0.797 (0.795–0.800) | 0.431 |

The ratio makes practically no difference: the ranges overlap, and 156,337 training rows are already plenty for 25 coefficients. 90/10 scores marginally highest but also varies the most, because its test set has only 3,674 at-risk people. 80/20 is kept for further work.

To change the ratio, this step has to split the full cleaned data again (80/20 included), so its numbers differ slightly from steps 5–6, and some records in the new test sets were in the training set used to choose the 25 columns in step 6. These scores are therefore only used to choose a ratio, not as a final evaluation of the model.

![ROC-AUC for different train/test ratios](reports/figures/split_ratios_roc_auc.png)

*Mean ROC-AUC over 5 random splits for each ratio; whiskers show the lowest and highest value. Labels are in Bosnian.*

## Pipeline

| Step | Notebook | What it does |
|---|---|---|
| 1 | [`01_data_cleaning`](notebooks/01_data_cleaning.ipynb) | Downloads the CDC file, selects and renames variables, turns codebook values into real values (88 = "none" → 0; 77/99 = "don't know"/"refused" → missing), fixes a SAS import artifact (178,539 zeros loaded as 5.4e-79), applies plausibility checks (e.g. sleep < 3 h or > 18 h), removes incomplete records, and makes the stratified 80/20 split |
| 2 | [`02_eda`](notebooks/02_eda.ipynb) | Exploratory analysis of the raw survey: structure, missing-data patterns, distributions, outliers (IQR and z-score), Cramér's V, Spearman correlations, multilevel analysis by age group, proposed imputation and transformations |
| 3 | [`03_problem_definition`](notebooks/03_problem_definition.ipynb) | Defines and compares three ML problems on the data: (A) binary classification of frequent mental distress, (B) BMI regression, (C) clustering of lifestyle profiles. Problem A is chosen |
| 4 | [`04_feature_selection`](notebooks/04_feature_selection.ipynb) | Feature selection and engineering **on the training set only**: association with the target, redundancy, a data-leakage check, feature groups and scenarios, new features with fixed external thresholds |
| 5 | [`05_logistic_regression`](notebooks/05_logistic_regression.ipynb) | Trains and evaluates logistic regression on the fixed split |
| 6 | [`06_feature_reduction`](notebooks/06_feature_reduction.ipynb) | Removes the columns whose correlation with the target is below 0.05 (measured on the training set only) and retrains the same logistic regression to compare |
| 7 | [`07_split_ratios`](notebooks/07_split_ratios.ipynb) | Trains the same model on the same 25 columns with 60/40, 70/30, 80/20 and 90/10 train/test splits, and repeats each split with 5 seeds to see how much of the difference is chance |

### Decisions worth highlighting

- **Target choice.** `MENTHLTH ≥ 14` (a current-state measure, also used by the CDC) instead of `ADDEPEV3` ("ever diagnosed with depression"), which describes lifetime history rather than current risk.
- **Data leakage.** The depression-diagnosis variable is kept in the cleaned file only as a labelled example (`LEAK_dijagnoza_depresije`) and is never used as an input. Variables that directly describe mental health (`POORHLTH`, `DECIDE`) were excluded.
- **No information from the test set.** All exploratory feature work uses the training set; engineered features use fixed published thresholds (7–9 h sleep, WHO BMI classes) instead of values learned from the data.
- **Unknown income kept.** About 20% of respondents did not report income; it is kept as its own category instead of dropping those rows.
- **Was dropping incomplete records biased?** Notebook 1 compares kept and dropped records (risk share, age, sex) before deciding.

### Change after submission

In the version handed in for the course, the final notebook merged the train and test files and split them again. That put records already examined during feature selection into the new test set. The notebook now uses the original split from step 1. The results barely moved (ROC-AUC 0.797 in both versions; precision 0.314 → 0.317), so the earlier evaluation was not inflated, but the method is now correct. The PDF report for step 5 in `reports/` is the submitted version and shows the earlier numbers.

## Next steps

- Gradient-boosted trees (LightGBM / XGBoost) and a comparison on PR-AUC, which suits a 14% positive class better than ROC-AUC.
- Tune the decision threshold for a chosen recall target instead of using 0.5.
- Probability calibration and a fairness check across sex and age groups.
- A habits-only model, to measure how much daily habits add on top of demographics and self-rated health.
- Use the survey weights (`_LLCPWT`) for population-level estimates.

## Project structure

```text
mental-health-risk-ml/
├── notebooks/              # the seven steps above (Bosnian)
├── src/brfss/              # shared code: paths, data download, codebook recoding, target and features
├── tests/                  # pytest tests for src/brfss
├── reports/                # course reports as PDF (Bosnian) and figures used here
├── data/                   # raw and processed data (generated, not in git)
├── outputs/                # figures and result JSON from each notebook (generated, not in git)
├── pyproject.toml
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/AnurZ/mental-health-risk-ml.git
cd mental-health-risk-ml
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                                     # makes src/brfss importable from the notebooks
pytest                                               # quick tests, no data needed
jupyter notebook notebooks/                          # then run 01 to 07 in order
```

Notebook 01 downloads the data (about 65 MB zipped, 800 MB unzipped) from the CDC into `data/raw/` on first run and writes the cleaned train/test files to `data/processed/`. Everything runs on a laptop with 8 GB of RAM; the full pipeline takes a few minutes.

## Data

[CDC Behavioral Risk Factor Surveillance System (BRFSS), 2025 annual data](https://www.cdc.gov/brfss/annual_data/annual_2025.html): a yearly US telephone survey of adults about health behaviours and conditions. The data is public and anonymised and is not stored in this repository.

## Limitations and responsible use

This is a course project on self-reported survey data, not a clinical tool. The target is self-reported bad mental-health days, not a diagnosis. BRFSS measures sleep **duration**, not sleep quality. The associations above are correlations, not causes. A screening model like this should never be used to make decisions about individuals without clinical oversight.
