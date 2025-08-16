# Chicago Crime Arrest Prediction

**Goal**

Predict whether an **arrest** will occur for a reported crime in Chicago by combining historical crime incidents with **community-level socioeconomic indicators** (e.g., poverty %, per-capita income, hardship index). The project delivers an end-to-end, reproducible pipeline (data cleaning → feature engineering → model comparison → threshold tuning) and a final **XGBoost** model saved as reusable artifacts.


## Quick Start

1) **Place data**

DATA602_datasets/
├─ Census_Data_-_Selected_socioeconomic_indicators_in_Chicago__2008___2012_20250408.csv
├─ Chicago_Crimes_2008_to_2011.csv
└─ Chicago_Crimes_2012_to_2017.csv

2) **Create environment**
```bash
# from requirements (recommended)
pip install -r requirements.txt

# or minimal set
pip install pandas numpy scikit-learn scipy lightgbm xgboost joblib pyarrow matplotlib

	3.	Run the notebook
	•	Open Final.ipynb and run it. 
 It will:
	•	load, clean, and join datasets,
	•	engineer features,
	•	train & evaluate multiple models,
	•	tune the decision threshold,
	•	save the chosen model + preprocessor + metadata.

Final Test Performance (XGBoost, tuned threshold)
AUC 0.913 · F1 0.758 · Precision 0.839 · Recall 0.691 · Accuracy 0.882

Artifacts created
	•	preprocess.joblib — fitted ColumnTransformer
	•	model_xgb.joblib — fitted XGBClassifier
	•	metadata_xgb.joblib — {"threshold": float, "feature_names": [...]}

⸻

**Project Flow**

    START
      |
      v
    [Load raw datasets: crimes (2008–2017) + census socioeconomic]
      |
      v
    [Clean & normalize schema (headers, dtypes, booleans)]
      |
      v
    [Drop rows with null Community Area (can’t join)]
      |
      v
    [LEFT JOIN crimes ← census on Community Area]
      |
      v
    [Feature engineering]
      - Parse Date → Hour, DayOfWeek(1–7), Month
      - Socio: Poverty %, Per-Capita Income, Hardship Index
      - Categorical: Primary Type, Location Description, Domestic
      - Target: Label = (Arrest == True)
      |
      v
    [Train/Test split (stratified by Label)]
      |
      v
    [Preprocess]
      - OneHotEncode categoricals (handle_unknown='ignore')
      - Passthrough numerics
      - Sparse design matrix (~191 cols)
      |
      v
    [Modeling]
      - Logistic Regression (baseline)
      - Random Forest (sampled)
      - LightGBM
      - XGBoost  ← best
      |
      v
    [Threshold tuning on validation (maximize F1)]
      |
      v
    [Final test metrics + importance + error analysis]
      |
      v
    [Save artifacts + predict helpers]
      |
      v
    STOP


⸻

**Data**

Crime records (CPD)
	•	Chicago_Crimes_2008_to_2011.csv
	•	Chicago_Crimes_2012_to_2017.csv
Fields used: Date, Primary Type, Location Description, Domestic, Community Area, Arrest, plus identifiers.

Socioeconomic indicators (City of Chicago)
	•	Census_Data_-_Selected_socioeconomic_indicators_in_Chicago__2008___2012_20250408.csv
Fields used: Community Area Number, PERCENT HOUSEHOLDS BELOW POVERTY, PER CAPITA INCOME, HARDSHIP INDEX.

Join key
Community Area (crime) ↔ Community Area Number (census).
Rows without a community area are dropped before the join since they cannot be matched.

Note: Raw CSVs are large and not tracked. See .gitignore.

⸻

**Cleaning & Preprocessing**
	•	Robust CSV reads (handle malformed rows), unify headers, strip whitespace, normalize booleans.
	•	Coerce Community Area to integer; drop rows with missing community area (cannot be joined to census).
	•	Left join crimes ↔ census on community area.
	•	Parse Date with pd.to_datetime(..., errors="coerce").
	•	Target: Label = (Arrest == True) → {0,1}.
	•	Remove only columns not used for modeling (e.g., large geocoordinates), keeping ID fields elsewhere for traceability.

⸻

**Feature Engineering**

Time features (from Date)
	•	Hour (0–23)
	•	DayOfWeek (1–7, Spark-style Sun=1..Sat=7)
	•	Month (1–12)

Socioeconomic features (from census join)
	•	PERCENT HOUSEHOLDS BELOW POVERTY
	•	PER CAPITA INCOME
	•	HARDSHIP INDEX

Categorical features
	•	Primary Type
	•	Location Description
	•	Domestic (stored as "True"/"False" consistently)

Modeling feature set (9 total)
	•	Numeric (6): Hour, DayOfWeek, Month, PERCENT HOUSEHOLDS BELOW POVERTY, PER CAPITA INCOME, HARDSHIP INDEX
	•	Categorical (3): Primary Type, Location Description, Domestic

Preprocessor (ColumnTransformer)
	•	OneHotEncoder(handle_unknown="ignore") for categoricals
	•	Passthrough for numerics
	•	Output: sparse matrix (~191 columns after one-hot)

⸻

**Modeling & Tuning**

Split
Stratified train/test split to preserve class balance.

Models compared
	•	Logistic Regression (class_weight="balanced", solver sag/saga, up to 1k iters)
	•	Random Forest (trained on a stratified sample for compute efficiency, class_weight="balanced_subsample")
	•	LightGBM (early stopping on validation; balanced class weights)
	•	XGBoost (early stopping on validation; scale_pos_weight ≈ negatives/positives)

Threshold tuning (per model)
	1.	Hold out a validation slice from training.
	2.	Compute the precision–recall curve.
	3.	Choose the probability threshold that maximizes F1.
	4.	Apply that threshold to the unseen test set and report metrics.

⸻

**Results**

Test set (each model evaluated at its tuned threshold)

Model	AUC	F1	Precision	Recall	Accuracy
Logistic Regression (balanced)	0.622	0.441	0.329	0.666	0.549
Random Forest (sampled)	0.897	0.741	0.846	0.660	0.877
LightGBM	0.911	0.753	0.846	0.679	0.881
XGBoost (final)	0.913	0.758	0.839	0.691	0.882


Additional: PR-AUC ≈ 0.859 (XGBoost), 0.855 (LightGBM).

Why XGBoost?
It edges LightGBM on AUC and F1 while maintaining a strong precision/recall balance. Both boosted trees significantly outperform the linear and bagging baselines on this tabular problem.

⸻
Explainability & Error Analysis

Feature importance
	•	Gain (tree-internal) and permutation (model-agnostic) highlight time (Hour) and socioeconomics (Poverty %, Hardship, Income) as global drivers.
	•	Several crime categories/locations (e.g., NARCOTICS, PROSTITUTION, specific retail/transport settings) are highly predictive.

High-confidence errors
	•	False positives cluster in NARCOTICS on street/sidewalk (very high arrest probabilities despite some no-arrest outcomes).
	•	False negatives include ROBBERY/THEFT contexts (ATMs, residential driveways), suggesting value in finer geography/time bins or simple keyword flags.

Per-type thresholds (explored, not adopted)
	•	Learning thresholds per Primary Type boosted recall but reduced overall precision and F1. We kept a single global threshold for clarity and stability; per-type thresholds are documented as future work if recall is prioritized.
 
⸻
Loading artifacts

    import pandas as pd, joblib

    pre = joblib.load("preprocess.joblib")
    model = joblib.load("model_xgb.joblib")
    meta = joblib.load("metadata_xgb.joblib")
    THR  = float(meta["threshold"])

⸻
Reproducibility Checklist
	•	Fixed random seeds (random_state=42) where applicable
	•	Stratified train/test split
	•	Threshold tuned on a validation slice from training (no test leakage)
	•	All required artifacts saved (preprocessor, model, threshold)
	•	Inference helpers use exactly the saved artifacts

⸻

Limitations & Future Work
	•	No fine-grained geography (beyond community area); adding district/beat or spatial features could help.
	•	No text features from Description; simple keyword flags (e.g., weapons, narcotics mentions) may improve recall.
	•	Probability calibration (e.g., isotonic) if scores are used directly across settings.
	•	Per-segment thresholds: explored; adopt with governance if recall is prioritized for certain crime types.

⸻


