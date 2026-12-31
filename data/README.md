# Data access and dictionary

Place your authorized learner-supplied synthetic file at `data/waze_dataset.csv`. It is not redistributed in this public repository. The actual CSV has 14,999 rows and 13 columns, including a unique ID in addition to the twelve described course variables.

| Field | Meaning |
|---|---|
| ID | Unique user record; excluded from model |
| label | retained/churned; 700 missing, excluded from supervised fitting |
| sessions | Monthly app opens |
| drives | Monthly drives of at least 1 km |
| device | Device type (Android/iPhone) |
| total_sessions | Estimated total sessions since onboarding |
| n_days_after_onboarding | Days since onboarding |
| total_navigations_fav1 / fav2 | Historical navigation counts to favorites |
| driven_km_drives | Monthly total distance (km) |
| duration_minutes_drives | Monthly total drive duration (minutes) |
| activity_days | Monthly days opening app |
| driving_days | Monthly days with drives |

The data are fictional and cannot establish real Waze behavior. Predictor and outcome windows overlap; prospective use requires earlier historical features and a future target period.
