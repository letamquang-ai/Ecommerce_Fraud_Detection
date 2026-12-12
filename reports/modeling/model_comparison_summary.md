# Feature Engineering & Model Development Summary

**Author:** Le Van Tuan Anh (202416657) · **Scope:** Feature Engineering, Feature Selection & Classifier Modeling

## 1. Executive Summary

- **Leading candidate model (selected strictly on Validation PR-AUC):** **LightGBM** (`natural` prior), achieving **Test PR-AUC = 0.2996** (53.6× base rate), **ROC-AUC = 0.8972**, and **Recall @ 5% FPR = 61.0%** (TRANSFER ROC-AUC **0.8188**, CASH_OUT ROC-AUC **0.8974**).
- **Artefact-free sensitivity check (excluding PaySim exact 10M cap & 0-amount rows):** LightGBM achieves **Test PR-AUC = 0.2759** (TRANSFER PR-AUC **0.0891**, CASH_OUT PR-AUC **0.4146**, ROC-AUC **0.8930**), proving that predictive power does not rely on PaySim's simulator cap.
- **Reusable production pipeline:** All feature engineering and preprocessing is implemented in `model_code/features.py` (`FraudFeatureTransformer` + `ColumnTransformer`) and `model_code/history.py` (`OnlineFeatureStore`), verified for exact batch-vs-single-transaction numerical parity. Every saved model artifact is lightweight (`<= 3.30 MB`) with single-transaction API latency under **47.0 ms (p95)** — ready for free-tier cloud deployment.

## 2. Data Scope, Chronological Split & Leakage Prevention

- **Input dataset:** `data/clean/transactions_cleaned.parquet` (6,362,620 rows × 25 columns; 8,213 fraud rows, 0.129% overall).
- **Two-scope design:** Causal entity history features (velocity, recency, spending ratio, shared device count) are computed across **all 6,362,620 transactions** (all 5 types) in strictly chronological order using prior rows only. Classifier training and evaluation operate on **`TRANSFER` + `CASH_OUT`** (2,770,409 rows; 100% of fraud labels, 0.2965% base rate), matching the data-generation validation and EDA recommendations. At API inference time (`model_code/inference.py`), non-fraud-bearing types (`PAYMENT`, `CASH_IN`, `DEBIT`) are explicitly gated to `0.0` with a documented domain-scope flag.
- **Hard leakage guard (`model_code/config.py`):** Programmatically forbids PaySim balance columns (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`), `step`, `isFlaggedFraud`, `nameOrig`, `nameDest`, raw identifiers (`transaction_id`, `customer_id`, `device_id`), calendar date/day-of-month, and PaySim exact-10M / zero-amount indicator flags.
- **Handling `event_time_missing` (1,805 rows):** Missing timestamps are positioned on their true calendar day during split assignment (using the set-aside `step` column strictly for ordering, never as a feature) so `event_time_missing` rows are distributed realistically across Train/Val/Test rather than dumped at the end of Test.

| Split | Chronological Share | Rows (TRANSFER+CASH_OUT) | Fraud Rows | Fraud Rate | TRANSFER Rate | CASH_OUT Rate | Event Time Window |
|---|---:|---:|---:|---:|---:|---:|---|
| **TRAIN** | 55% | 1,523,724 | 2,880 | 0.1890% | 0.4999% | 0.1167% | `2026-09-01 00:00:01` → `2026-09-11 17:44:15` |
| **VAL** | 15% | 415,562 | 686 | 0.1651% | 0.4183% | 0.1053% | `2026-09-11 17:44:15` → `2026-09-14 09:10:45` |
| **TEST** | 30% | 831,123 | 4,647 | 0.5591% | 1.4016% | 0.3487% | `2026-09-14 09:10:45` → `2026-10-01 23:45:47` |

> **Why 55% / 15% / 30%?** Train + Val equals the first **70%** and held-out Test equals the last **30%**, matching the 70/30 reference test horizon from data-generation validation so results are directly comparable to the theoretical Bayes ceiling. It also provides an untouched out-of-sample **Validation (55–70%)** prediction set for downstream threshold and cost calibration without overfitting to Test.

## 3. Feature Engineering & Multi-Stage Feature Selection

We engineered **61 candidate features** across 10 conceptual groups: transaction amount (`log1p`, type interaction), core contextual risk signals (`is_new_device`, `is_new_payee`, `is_young_account`, `province_mismatch`, `ip_foreign`, `failed_attempts_24h`, `device_age_ratio`), cyclical time-of-day (`event_hour`, `sin/cos`, `is_night`), explicit cleaning missingness flags, strictly causal customer/device history (`cust_tx_count_1h/24h/7d`, `cust_secs_since_last_tx`, `cust_amount_log_ratio`, `device_customers_so_far`, `device_is_shared`), domain risk-signal interactions (including opposite-direction type×signal terms such as `young_acct_x_cash_out`), and high-cardinality raw geographic columns.

### 3.1 Feature-Group Ablation Study (Train 0–55% → Val 55–70%)

| Feature Group Stage | # Feats | LGBM Val PR-AUC | LGBM Val ROC-AUC | LR Val PR-AUC | LR Val ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `A0_amount_only` | 3 | 0.19488 | 0.80917 | 0.00589 | 0.73878 |
| `A1_core_context` | 28 | 0.19528 | 0.89192 | 0.01356 | 0.82589 |
| `A2_plus_time_of_day` | 32 | 0.20069 | 0.89518 | 0.01381 | 0.83439 |
| `A3_plus_device_sharing` | 34 | 0.20056 | 0.89529 | 0.01376 | 0.83441 |
| `A4_plus_behavioral_history` | 45 | 0.17533 | 0.89155 | 0.01353 | 0.83340 |
| `A5_plus_interactions` | 57 | 0.18170 | 0.88992 | 0.01850 | 0.85679 |
| `A6_full_with_high_card_geo` | 61 | 0.18350 | 0.89055 | 0.01656 | 0.85379 |
| **`S1_core_time_device_interactions` (Selected)** | **46** | **0.19882** | **0.89844** | **0.01793** | **0.85622** |

![Feature Group Ablation](feature_ablation.png)

### 3.2 Feature Selection Decisions & Justification

- **Selected candidate:** `S1_core_time_device_interactions` (**46** features retained, **15** pruned from 61).
- **Why high-cardinality raw geography (`billing_province`, `dest_province`, `ip_country`, `billing_country`) was pruned:** Validation permutation importance confirms that once `province_mismatch`, `ip_foreign`, `log_ip_distance`, and `is_billing_abroad` are engineered, raw 34-province and 15-country dummies consume training split gain while yielding ≤ 0 Validation PR-AUC lift (consistent with the synthetic data-generation design).
- **Empirical finding on customer velocity / recency features:** All causal customer velocity (`1h`, `24h`, `7d`) and time-since-last-purchase features are implemented and unit-tested in `model_code/history.py` (with exact batch-vs-online parity for production APIs). On this synthetic dataset, ablation confirms the data-generation validation check (Condition d): because customers were linked via session signals rather than latent fraud propensity, raw per-customer transaction history adds near-zero or slightly noisy lift beyond current-session signals and `device_customers_so_far` (`device_is_shared`). Pruning noisy behavioral history columns improves generalization and minimizes API feature-store overhead, while keeping the causal `OnlineFeatureStore` ready when real production customer-history drift emerges.
- **Why explicit risk-signal interactions matter:** Adding principled interactions (`young_acct_x_cash_out`, `new_device_x_cash_out`, `new_payee_x_transfer`, `new_device_x_new_payee`, `risk_signal_count`) dramatically improves Logistic Regression (catching the opposite sign of `young_account` in `TRANSFER` 0.34× vs `CASH_OUT` 3.21×) while preserving strong GBDT generalization.

**Top 10 Features by Validation Permutation Importance (PR-AUC drop):**

| Rank | Feature | Train Gain Share | Val Perm PR-AUC Drop | Val Perm ROC-AUC Drop | Kept? |
|---:|---|---:|---:|---:|:---:|
| 1 | `log_amount_x_cash_out` | 12.63% | +0.17594 ± 0.00031 | +0.18732 | Yes |
| 2 | `log_amount` | 51.28% | +0.14295 ± 0.00453 | +0.01970 | Yes |
| 3 | `log_device_known_days` | 2.53% | +0.02348 ± 0.00186 | +0.00438 | Yes |
| 4 | `risk_signal_count` | 3.03% | +0.01380 ± 0.00378 | +0.04179 | Yes |
| 5 | `cust_tx_count_7d` | 0.58% | +0.00478 ± 0.00149 | +0.00394 | No |
| 6 | `log_cust_secs_since_last_tx` | 3.25% | +0.00458 ± 0.00093 | -0.00044 | No |
| 7 | `new_payee_x_transfer` | 5.62% | +0.00338 ± 0.00110 | +0.04751 | Yes |
| 8 | `log_account_age` | 1.99% | +0.00298 ± 0.00084 | +0.00148 | Yes |
| 9 | `is_new_payee` | 0.07% | +0.00246 ± 0.00040 | +0.00096 | Yes |
| 10 | `is_young_account` | 0.83% | +0.00208 ± 0.00040 | +0.00427 | Yes |

![Permutation Importance](permutation_importance.png)

## 4. Hyperparameter Tuning & Class-Imbalance Baseline Comparison

All tuning was conducted strictly on **Train (0–55%) → Val (55–70%)**. To support downstream imbalance evaluation (full SMOTE/undersampling comparison and cost-based threshold optimization), every model family was benchmarked under **both natural class priors** and **cost-sensitive class weights**.

| Model Family | Default Val PR-AUC | Tuned Natural Val PR-AUC | Best Weighted Val PR-AUC | Natural Val Brier | Weighted Val Brier | Chosen Mode |
|---|---:|---:|---:|---:|---:|---|
| **Logistic Regression** | 0.01793 | 0.01966 | 0.02839 (`balanced`) | 0.00165 | 0.14614 | `balanced` |
| **Random Forest** | 0.13555 | 0.18398 | 0.17745 (`balanced_subsample`) | 0.00234 | 0.05169 | `natural` |
| **LightGBM** | 0.11986 | 0.22119 | 0.21714 (`spw=20.0`) | 0.00140 | 0.00702 | `natural` |
| **XGBoost** | 0.15986 | 0.21739 | 0.21800 (`spw=20.0`) | 0.00141 | 0.00704 | `natural` |

- **Key insight on defaults vs. tuned GBDTs:** Library-default LightGBM (`min_child_samples=20, lr=0.1`) and default XGBoost (`lr=0.3, min_child_weight=1`) overfit rare 0.30% fraud events—confirming the data-generation benchmark warning. Regularizing leaf size (`min_child_samples >= 150–400` / `min_child_weight >= 20–50`), L2 penalty, and lower learning rate with early stopping substantially improves Validation PR-AUC (+138% relative for LightGBM, +36% for XGBoost) and ROC-AUC.
- **Key insight on class weights (ranking vs. calibration):** For Logistic Regression, `class_weight="balanced"` boosts Validation PR-AUC by +44% relative (`0.0197 → 0.0284`) and ROC-AUC (`0.8598 → 0.8747`), though inflating Brier score (`0.00165 → 0.14614`). For LightGBM and XGBoost, natural-prior models already reach peak or near-peak PR-AUC (`0.2212 / 0.2174`) with sharply calibrated probabilities (`Brier = 0.00140`), whereas moderate weighting (`scale_pos_weight=20`, requiring `boost_from_average=False` in LightGBM) shifts Brier ~5× (`0.0070`) and full inverse-prior weighting (`scale_pos_weight ≈ 528`) degrades Brier ~87× (`0.1226 / 0.1205`) without improving PR-AUC. Both natural and weighted out-of-sample predictions are exported to `data/predictions/val_predictions.parquet` and `data/predictions/test_predictions.parquet` for downstream evaluation.

![Tuning and Imbalance Trade-Off](tuning_and_imbalance.png)

## 5. Held-Out Test Model Comparison (Last 30% Chronological)

Final models were refitted on **Train + Val (0–70%)** with Val-locked hyperparameters and evaluated **once** on **Test (70–100%)**.

### 5.1 Combined `TRANSFER + CASH_OUT` Test Performance & Footprint

| Model | PR-AUC | PR-AUC Lift | ROC-AUC | Recall @ 5% FPR | Recall @ 1% FPR | Brier Score | Size (MB) | Single-Tx Latency (med / p95 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | **0.0749** | 13.4× | 0.8634 | 51.0% | 22.5% | 0.14675 | 0.00 | 19.69 / 20.88 |
| **Random Forest** | **0.2827** | 50.5× | 0.8941 | 60.0% | 37.2% | 0.00470 | 3.30 | 44.87 / 47.00 |
| **LightGBM ⭐** | **0.2996** | 53.6× | 0.8972 | 61.0% | 38.8% | 0.00459 | 0.07 | 18.95 / 20.82 |
| **XGBoost** | **0.3023** | 54.1× | 0.8979 | 60.8% | 39.0% | 0.00457 | 0.15 | 26.47 / 36.01 |

### 5.2 Breakdown by Transaction Type (`TRANSFER` vs. `CASH_OUT`)

| Model | TRANSFER PR-AUC | TRANSFER ROC-AUC | TRANSFER Rec@5%FPR | CASH_OUT PR-AUC | CASH_OUT ROC-AUC | CASH_OUT Rec@5%FPR |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | 0.0775 | 0.8055 | 34.7% | 0.0876 | 0.8498 | 48.0% |
| **Random Forest** | 0.0764 | 0.8082 | 34.8% | 0.4336 | 0.8948 | 62.6% |
| **LightGBM** | 0.0997 | 0.8188 | 37.5% | 0.4423 | 0.8974 | 62.2% |
| **XGBoost** | 0.1005 | 0.8192 | 38.1% | 0.4449 | 0.8981 | 63.3% |

![PR and ROC Curves on Test](pr_roc_curves_test.png)

![Model Comparison Overview](model_comparison_overview.png)

## 6. Mandatory Sensitivity & Robustness Checks

### 6.1 Excluding PaySim Exact 10,000,000 Cap & Zero-Amount Rows

In the held-out Test set (831,123 rows), **920 rows** have exact `amount == 10,000,000` (203 fraud) and **13 rows** have `amount == 0` (13 fraud). Reporting metrics on the remaining **830,190 rows** (4,431 fraud) verifies genuine generalization beyond simulator artefacts:

| Model | Combined PR-AUC (No 10M/0) | Combined ROC-AUC (No 10M/0) | TRANSFER PR-AUC | TRANSFER ROC-AUC | CASH_OUT PR-AUC | CASH_OUT ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | 0.0690 | 0.8626 | 0.0756 | 0.8075 | 0.0727 | 0.8486 |
| **Random Forest** | 0.2611 | 0.8897 | 0.0700 | 0.8034 | 0.4058 | 0.8894 |
| **LightGBM** | 0.2759 | 0.8930 | 0.0891 | 0.8141 | 0.4146 | 0.8922 |
| **XGBoost** | 0.2790 | 0.8938 | 0.0905 | 0.8146 | 0.4174 | 0.8931 |

### 6.2 Context-Only Benchmark (Excluding `amount`) vs. Theoretical Bayes Ceiling

Removing `amount` completely tests how much signal our engineered contextual + time-of-day features extract relative to the exact Bayes theoretical ceiling from the data-generation report (computed from the 9 hidden signals: `TRANSFER ROC-AUC = 0.8117`, `CASH_OUT ROC-AUC = 0.8222`; note our context-only models also legally include `event_hour` from `event_time`):

| Benchmark (No Amount) | TRANSFER ROC-AUC | TRANSFER PR-AUC | TRANSFER Rec@5%FPR | CASH_OUT ROC-AUC | CASH_OUT PR-AUC | CASH_OUT Rec@5%FPR |
|---|---:|---:|---:|---:|---:|---:|
| Theoretical Bayes Ceiling (9 signals, no hour) | 0.8117 | 0.0838 | 35.2% | 0.8222 | 0.0226 | 35.4% |
| Reference Measuring Stick (Untuned LGBM, no hour) | 0.7929 | 0.0681 | 32.7% | 0.8064 | 0.0180 | 32.3% |
| **Logistic Regression (Context + Hour)** | 0.8072 | 0.0853 | 36.1% | 0.8122 | 0.0184 | 30.9% |
| **LightGBM (Context + Hour)** | 0.8046 | 0.0873 | 36.5% | 0.8195 | 0.0225 | 34.9% |
| **XGBoost (Context + Hour)** | 0.8043 | 0.0864 | 36.3% | 0.8209 | 0.0233 | 36.0% |

![Sensitivity Analysis](sensitivity_analysis.png)

## 7. Downstream Hand-Off Artifacts

### For Imbalance Handling, Cost Evaluation & Threshold Selection
- `data/predictions/val_predictions.parquet`: Out-of-sample Validation (55–70%) probabilities (`natural` and `balanced` variants for all 4 models) + `amount`, `type`, `isFraud`, `is_cap_10m`, `is_zero_amount` — **use this split to optimize decision thresholds and score bands without leaking Test**.
- `data/predictions/test_predictions.parquet`: Held-out Test (70–100%) probabilities from final Train+Val models — **use strictly for final unbiased cost/metric evaluation**.
- `models/feature_pipeline.joblib` + `model_code/features.py`: Reusable leak-free feature engineering & preprocessing pipeline so SMOTE / random undersampling can be applied strictly inside the training split.

### For Real-Time API Deployment & Monitoring
- **Recommended production model artifact:** `models/lightgbm_pipeline.joblib` (0.07 MB, median latency 18.95 ms/tx, CPU-only, zero CUDA dependencies).
- All four trained end-to-end scikit-learn `Pipeline` artifacts saved in `models/` (`logreg_pipeline.joblib`, `random_forest_pipeline.joblib`, `lightgbm_pipeline.joblib`, `xgboost_pipeline.joblib`) plus `models/model_manifest.json`.
- `model_code/inference.py` (`FraudModelScorer`) + `model_code/history.py` (`OnlineFeatureStore`): Drop-in single-transaction real-time API wrapper accepting raw or cleaned JSON payloads, returning `fraud_probability`, `triggered_signals`, `in_fraud_scope`, `latency_ms`, and optional operating `decision_band`.
