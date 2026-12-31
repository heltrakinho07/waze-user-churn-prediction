# Waze User Churn Prediction

**English** | [Português](README.pt.md)

Independent, AI-assisted learning portfolio inspired by the Google Advanced Data Analytics Professional Certificate, using the learner-supplied synthetic Waze dataset. This milestone models **monthly churn vs retention** with binomial logistic regression. It is not affiliated with Waze and is not a production predictor.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white) ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter)

## Data and methodology

- 14,999 records, 13 columns including the unique user ID; 700 targets missing.
- 14,299 labeled users; 2,536 churned (17.74%); 11,763 retained.
- Separate stratified training (9,151), validation (2,288) and test (2,860) samples.
- Log transformations, engineered distance per driving day, training-only correlation pruning, imputation and scaling.
- Compare unweighted and balanced logistic regression on validation; select the model and F1-optimized threshold on validation before test evaluation.
- Assess numeric VIF, exploratory observed-logit trends, discrimination, calibration and confusion matrices.

## Holdout results

| Metric | Unweighted default 0.50 | Selected threshold 0.240 |
|---|---:|---:|
| Accuracy | 82.24% | 72.59% |
| Balanced accuracy | 52.76% | 65.85% |
| Churn precision | 49.32% | 33.49% |
| Churn recall | 7.10% | 55.42% |
| Churn F1 | 0.124 | 0.418 |
| ROC AUC | 0.740 | 0.740 |
| Average precision | 0.367 | 0.367 |

The majority-only accuracy benchmark is 82.27% with zero churn recall. The selected unweighted model identifies 281 of 507 churned users, with 558 false positives. Threshold adjustment increases detection but reduces precision; intervention costs and benefits are not known.

![Holdout confusion matrix](visualizations/confusion_matrix.svg)

More driving days and greater tenure have negative adjusted associations with churn. This does not establish causality.

## Explore the project

- [Jupyter notebook](notebooks/01_logistic_regression.ipynb)
- [Reproducible Python source](src/churn_analysis.py)
- [PACE study strategy (EN)](reports/pace_strategy.en.md) · [PT](reports/pace_strategy.pt.md)
- [Executive summary (EN)](reports/executive_summary.en.md) · [PT](reports/executive_summary.pt.md)
- [Aggregate JSON results](results/summary.json)
- [Charts and diagnostic visualizations](visualizations/README.md)
- [Data access and dictionary](data/README.md)

## Reproduce locally

```bash
git clone https://github.com/heltrakinho07/waze-user-churn-prediction.git
cd waze-user-churn-prediction
python -m venv .venv
# Activate the virtual environment
python -m pip install -r requirements.txt
# Place your authorized CSV in data/waze_dataset.csv
python src/churn_analysis.py data/waze_dataset.csv
jupyter notebook notebooks/01_logistic_regression.ipynb
```

## Limitations and next steps

The feature and target windows overlap within the same month; this is not a validated prospective prediction of next-month churn. Data are synthetic and contain inconsistent zero-driving-day distance records; ratio values for zero driving days are treated as missing. Independence beyond unique IDs and causal effects are not established. Assess temporal validation and collect pre-outcome features, establish intervention costs, calibrate probabilities, and assess the incremental value of retention campaigns before operational use.

The dataset, individual-level exports, and official course templates are excluded. Study code and analysis were developed with AI assistance for review and learning; official coursework remains separate.
