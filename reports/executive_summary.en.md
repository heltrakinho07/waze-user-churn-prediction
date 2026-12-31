# Executive summary — Monthly user churn

**Purpose.** Explore which app-use characteristics are associated with monthly churn and whether binomial logistic regression can distinguish churned from retained users in the supplied synthetic dataset.

**Approach.** Of 14,999 users, 14,299 have known labels (17.74% churn). The model uses driving days, tenure, distance, duration, session and historical navigation counts, engineered distance per driving day, and device, with redundant predictors removed. The data were separated into stratified training, validation and test sets before preprocessing. Validation selected an unweighted model and a 0.240 threshold.

**Holdout results (2,860 users).**

| Measure | Result |
|---|---:|
| ROC AUC | 0.740 |
| Average precision | 0.367 |
| Accuracy / balanced accuracy | 72.59% / 65.85% |
| Churn precision / recall | 33.49% / 55.42% |
| Churn F1 | 0.418 |

The selected threshold detects 281 of 507 churned users and produces 558 false positives. At the default threshold, the same unweighted model identifies only 36 churn cases. The retained-only baseline is 82.27% accurate but misses all churn. Driving frequency and tenure have negative adjusted associations with churn.

**Business implications.** A lower threshold identifies a larger at-risk segment but would also create unnecessary outreach. Quantify intervention cost and benefit, use voluntary retention interventions, and validate with randomized campaign tests.

**Recommendation.** This is not a validated next-month forecasting model: features and labels overlap within the same month and the data are synthetic. Collect pre-outcome data, validate chronologically, assess fairness and calibration, and compare alternative models before deployment. Coefficients describe associations rather than causal drivers.
