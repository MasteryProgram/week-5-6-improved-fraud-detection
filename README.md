# Improved Fraud Detection

End-to-end fraud detection on two datasets: **`Fraud_Data.csv`** (e-commerce transactions) and **`creditcard.csv`** (anonymised card transactions). The project cleans and enriches the data, engineers behavioural features, handles severe class imbalance, trains and compares models, and explains the best model with SHAP to produce business recommendations.

## Project structure

```
data/
  raw/         Fraud_Data.csv, IpAddress_to_Country.csv, creditcard.csv
  processed/   fraud_processed.csv (cleaned + geolocation-enriched)
src/
  data_loader.py     dataset loaders
  preprocessing.py   cleaning, time features, transaction velocity
  geolocation.py     IP -> integer -> country (range lookup)
  transformations.py scaling, one-hot encoding, SMOTE / undersampling
  modeling.py        model fitting, tuning, cross-validation helpers
  eda_utils.py       plotting helpers
notebooks/
  eda-fraud-data.ipynb     Task 1 — EDA for Fraud_Data
  eda-creditcard.ipynb     Task 1 — EDA for creditcard
  geolocation.ipynb        Task 1 — IP-to-country enrichment
  modeling.ipynb           Task 2 — baseline + ensemble training
  explainability.ipynb     Task 3 — SHAP explainability
models/      trained model artifacts (.joblib)
images/      EDA, evaluation, and SHAP plots
```

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows (Git Bash); use .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
```

Run the notebooks in this order: `geolocation` → `eda-*` → `modeling` → `explainability`.

---

## Task 1 — Data analysis & preprocessing

**Cleaning** (`src/preprocessing.py`): removed duplicates, parsed `signup_time`/`purchase_time` to datetime, coerced numeric types, imputed missing `age` with the median, dropped rows missing critical fields, and removed invalid (`age <= 0`) records.

**EDA** (`eda-fraud-data.ipynb`, `eda-creditcard.ipynb`): univariate distributions, feature-vs-target relationships, and class-imbalance quantification. Both datasets are highly imbalanced:

| Dataset | Rows | Fraud cases | Fraud rate |
|---|---:|---:|---:|
| `Fraud_Data` | 151,112 | 14,151 | **9.37%** |
| `creditcard` | 284,807 | 492 | **0.17%** |

**Geolocation** (`src/geolocation.py`, `geolocation.ipynb`): converted IPv4 addresses to 32-bit integers and mapped each transaction to a country via a range-based `merge_asof` lookup against `IpAddress_to_Country.csv`; unmatched IPs are labelled `Unknown`. Output saved to `data/processed/fraud_processed.csv`.

**Feature engineering** (`build_fraud_features`):
- `hour_of_day`, `day_of_week` from purchase time
- `time_since_signup` — hours between signup and purchase
- transaction-velocity counts per user and per device, including 7-day and 30-day rolling device windows

**Transformation** (`src/transformations.py`): standard-scaled numeric features; one-hot encoded categoricals (`source`, `browser`, `sex`, `country`, `day_of_week`).

**Class imbalance:** **SMOTE** for `Fraud_Data` (oversampling synthesises minority examples without discarding the large legitimate population) and **random undersampling** for `creditcard` (it is large enough that dropping majority rows is acceptable and SMOTE on PCA components adds little signal). Resampling is applied to the **training set only**, after the split, to avoid leakage.

## Task 2 — Model building & training

Stratified 80/20 train/test split (preserves the fraud ratio). Two models per dataset:

- **Logistic Regression** — interpretable baseline
- **Random Forest** — ensemble, with `GridSearchCV` tuning (`n_estimators`, `max_depth`) and 5-fold Stratified K-Fold cross-validation

Metrics: **AUC-PR** (primary, the right metric for rare-event detection), **F1**, precision/recall, and confusion matrices. See `modeling.ipynb`.

### Results — test set (20% hold-out, stratified)

**`Fraud_Data`** (test = 30,223 rows; 2,830 fraud). SMOTE on training; models trained on the Task 2 feature set *(time/velocity features not yet included — see Task 3 note)*:

| Model | AUC-PR | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.118 | 0.181 | 0.112 | 0.464 |
| Random Forest (basic) | **0.210** | **0.225** | 0.148 | 0.473 |
| Random Forest (tuned) | 0.158 | 0.196 | 0.124 | 0.471 |

**`creditcard`** (test = 56,962 rows; 98 fraud). Random undersampling on training:

| Model | AUC-PR | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.645 | 0.072 | 0.037 | 0.918 |
| Random Forest (basic) | **0.696** | 0.081 | 0.042 | 0.918 |
| Random Forest (tuned) | 0.691 | 0.065 | 0.034 | 0.908 |

**Selection & observations**
- **Random Forest is the best model** on AUC-PR for both datasets.
- The **GridSearch-"tuned" RF underperformed the basic RF on the hold-out set** — tuning maximised CV AUC-PR on the *resampled* training data, which did not generalise. The basic Random Forest is preferred.
- On `creditcard`, undersampling produces **very high recall (~0.92) but very low precision (~0.04)** — the model flags almost all fraud at the cost of many false positives; the high AUC-PR (~0.70) shows the ranking is still strong, so a higher decision threshold would trade recall for precision.

## Task 3 — Model explainability (SHAP)

Explained the **Random Forest on `Fraud_Data`** — chosen because its features are human-readable (unlike the anonymised `V1–V28` PCA components in `creditcard`), so attributions translate directly into business actions. See `explainability.ipynb`.

> **Note:** the Task 2 models were trained on `fraud_processed.csv`, which did **not** include the engineered time/velocity features. The explainability notebook rebuilds those features via `build_fraud_features()` and retrains the ensemble before explaining. This is also a large performance gain over the feature-poor model:
>
> | Random Forest on `Fraud_Data` | AUC-PR | F1 | Precision | Recall |
> |---|---:|---:|---:|---:|
> | Task 2 feature set (basic) | 0.210 | 0.225 | 0.148 | 0.473 |
> | **+ engineered features (Task 3)** | **0.711** | **0.608** | **0.537** | **0.699** |
>
> Confusion matrix (Task 3 model, test = 30,223): TN 25,691 · FP 1,702 · FN 853 · TP 1,977.

Contents:
- Built-in (impurity) feature importance — top 10
- SHAP global summary (beeswarm + bar) via `TreeExplainer`
- SHAP force plots for a true positive, false positive, and false negative
- Built-in vs SHAP comparison, top-5 drivers, and directional analysis

**Key drivers of fraud predictions**
1. `device_txn_count` (+) — device reuse: 1 txn/device ≈ 3% fraud, 5+ ≈ **90%**
2. `time_since_signup` (−) — purchases **<1h after signup are 99.5% fraud**
3. `device_txn_count_7d` / `_30d` (+) — short-window device velocity
4. `country_United States` / `country_Unknown` — geolocation signal
5. behavioural/velocity features dominate; `purchase_value`, `age`, and `hour_of_day` are only weakly predictive

**Business recommendations**
1. Require step-up verification (OTP / 3-D Secure) for purchases made **within 1 hour of signup**.
2. Apply **device-level velocity limits** — auto-hold transactions once a device exceeds ~3–4 in a short window.
3. Route transactions with **unresolved IP geolocation (`Unknown`)** to extra KYC / IP-reputation checks.
4. **De-prioritise amount-only rules** — `purchase_value` is weakly predictive, so they mostly create false positives; shift review capacity to velocity/recency signals.

## Deliverables

- Cleaned/enriched dataset: `data/processed/fraud_processed.csv`
- Trained models: `models/*.joblib` (incl. `fraud_random_forest_explained.joblib`)
- Plots: `images/` (EDA, confusion matrices, PR curves, feature importance, SHAP summary + force plots)
- Documentation: this README and the in-notebook write-ups
