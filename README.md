# Ecommerce Fraud Detection

**Hướng dẫn cho thành viên nhóm** — [Đọc kết quả, chuẩn bị slide và tích hợp mô hình vào API](docs/model_evaluation.md) · [Notebook đã chạy](evaluation.ipynb)

## Data generation

The data generation process used the fixed seed 20261204, below are the steps to generate the synthetic dataset.

```bash
# Python 3.12
python -m venv .venv
.venv/Scripts/activate            # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1. PaySim base dataset into data/external/, either with the Kaggle command (needs an API token)
kaggle datasets download -d rupakroy/online-payments-fraud-detection-dataset -p data/external
#    or downloaded by hand from https://www.kaggle.com/datasets/rupakroy/online-payments-fraud-detection-dataset
#    (the zip under any name, or the CSV inside it)

# 2. Build the merged raw dataset (about 3 minutes)
python -m gen_code.build_raw

# 3. Acceptance checks and report numbers (about 3 minutes each)
python -m gen_code.validate
python -m gen_code.validate --sensitivity
python -m gen_code.summary_stats

# Optional: the same measures on real data
python -m gen_code.ruler_on_ieee path/to/train_transaction.csv path/to/train_identity.csv   # IEEE-CIS
python -m gen_code.realism_baf path/to/Base.csv                                             # BAF (Feedzai)
```

**Outputs:**
- `data/raw/transactions_raw.parquet`: the merged raw dataset.
- `data/raw/transactions_raw_sample.csv`: every transaction of 2% of customers.
- `data/raw/manifest.json`: row counts, input checksum, seed, library versions.
- `data/private/`: the clean version and the log of every planted data-quality problem. The raw file has such problems on purpose, so that the exploratory analysis has real problems to find and the cleaning can be scored against the clean version.

**Documentation:**
- `docs/data_dictionary.md`: the data dictionary.
- `reports/data_generation/data_generation_report.pdf`: the technical report, the check results are the JSON files in the same folder.

## Exploratory Data Analysis

Run `jupyter lab` in the `root` directory, open `eda.ipynb` and run all cells. Remember to create the kernel for the environment.

**Outputs**
- 9 plot images in `reports/eda`.

**Documentation**
- `reports/eda/eda_report.pdf`.

## Data cleaning

The cleaning process needs `data/raw/transactions_raw.parquet` built above.

```bash
# 1. Clean the raw dataset (about 1 minute)
python -m clean_code.clean

# 2. Score the result against the clean version in data/private/ (only after a full build)
python -m clean_code.score
```

**Outputs:**
- `data/clean/transactions_cleaned.parquet`: one row per transaction, the columns for modelling, plus flags for values missing because something failed.
- `data/clean/paysim_source_columns.parquet`: the PaySim columns that are not features (balances, step, account names, `isFlaggedFraud`), by `transaction_id`, for checks only.
- `data/clean/cleaning_log.parquet`: every changed cell, with the rule and the value before and after.

**Documentation:**
- `docs/data_dictionary.md`, in section 5.
- `reports/data_cleaning/data_cleaning_report.pdf`: the rules, the evidence behind each, before/after comparison and the score, the counts are the JSON files in the same folder.

## Feature Engineering & Model Development

The modeling pipeline reads `data/clean/transactions_cleaned.parquet` (built above). All feature engineering, splitting, selection, training, and single-transaction inference code lives in `model_code/` (no notebook-only steps).

```bash
# 1. Compute strictly causal history features across all 6.36M rows & run feature selection / ablation
python -m model_code.select

# 2. Tune, compare (natural vs. weighted), refit on Train+Val (0-70%), evaluate Test (70-100%), run sensitivity checks & export artifacts
python -m model_code.train

# 3. Generate comparison charts and written summary report
python -m model_code.report

# 4. Verify leakage guards, causal history parity, and single-transaction inference
python -m model_code.test_pipeline
```

**Outputs:**
- `models/feature_pipeline.joblib`: standalone reusable scikit-learn feature engineering + preprocessing pipeline (for resampling experiments and API deployment).
- `models/{logreg,random_forest,lightgbm,xgboost}_pipeline.joblib`: lightweight end-to-end scikit-learn `Pipeline` artifacts (`<= 3.30 MB` each, CPU-only, real-time single-transaction API ready).
- `models/model_manifest.json`: schema, selected features, library versions, model sizes, latency benchmarks, and recommended candidate (`lightgbm`).
- `data/predictions/val_predictions.parquet` & `data/predictions/test_predictions.parquet`: out-of-sample Validation (55–70%) and held-out Test (70–100%) probabilities (natural and weighted variants for all 4 models) for downstream threshold and cost evaluation.

**Documentation:**
- `reports/modeling/model_comparison_summary.md`: full written summary with ablation, permutation importance, tuning/imbalance comparison, Test results, sensitivity checks (excluding PaySim's 10M cap and context-only ceiling benchmark), and downstream hand-off specs.
- `reports/modeling/*.json` & `reports/modeling/*.png`: structured result JSONs and 6 comparison figures.

## Imbalance Handling, Model Evaluation & Threshold Selection

See the [team guide in Vietnamese](docs/model_evaluation.md) for metric definitions and API integration, or the [decision memo](reports/evaluation/decision_memo.md) for the recommendation and limitations.

After installing the pinned dependencies and completing **Data cleaning** above, run from the repository root:

```bash
python -m eval_code.experiment
python -m unittest eval_code.test_evaluation
jupyter lab evaluation.ipynb
```

The experiment reuses the committed modeling feature list, tuning parameters and chronological split. It builds the history cache if absent and checks split summaries against the modeling report. Rebuild the cache after changing inputs. No baseline prediction files or trained models are required. Local intermediate models and validation scores stay under `data/evaluation/`. The notebook reads the generated tables and figures from [reports/evaluation](reports/evaluation/).

**Experiment design.** Keep preprocessing fitted on the original train partition. Compare five variants within each family using a fixed seed. Logistic regression, LightGBM and XGBoost use the best unweighted hyperparameters. Random Forest uses the smaller default (100 trees, depth 10) across all variants for CPU cost. Differences from the initial modeling stage include fixed iteration counts without early stopping and training only on the first 55% even for final scoring. This keeps the deployed model identical to the model used to set thresholds.

- Natural uses all training records. Weighted uses balanced weights for logistic regression and forest, or positive weight 20 for boosting.
- Random undersampling, random oversampling and SMOTENC target roughly one fraud per 50 legitimate records. Validation and test retain their original prevalence.
- SMOTENC operates separately by transaction type. It interpolates standardized log amounts, account and device ages and payee history among complete fraud examples. The categorical profile groups channel, OS, browser and device sharing. A fraud donor matching that profile supplies the remaining context. The transformer recomputes interactions. This approximation can weaken correlations with donor fields. Generated rows never enter the history store.

**Policy.** Rank candidates by minimum validation cost, breaking ties by average precision. For every distinct score boundary, consider all feasible higher block thresholds using a sliding minimum. Score ties stay together. Validation limits are 1% sent to review and 0.5% of legitimate transactions blocked. These are assumptions, not guarantees for future batches.

| Action | Expected cost in source units |
|---|---|
| Approve | Half the amount for fraud, zero for legitimate payments |
| Review | 0.5% of the median legitimate training amount per review, plus 10% of the missed loss for reviewed fraud |
| Block | 10% of that median on legitimate payments, zero for fraud |

Assume reviews catch 90% of fraud and release all legitimate payments. Net savings use approval of all transactions as the reference. Sensitivity varies missed loss by ±40%. Neither the monetary assumptions nor queue capacity have been validated by an operator. Alert precision, recall and F1 treat both review and block as positive. AP measures ranking. Scores after resampling should not be interpreted as calibrated probabilities.

**Deployment handoff.** Load `models/evaluation/pipeline.joblib` with `FraudModelScorer.from_path` and pass the `thresholds` object from its paired `models/evaluation/policy.json` to `score_transaction`. Apply the policy to TRANSFER and CASH_OUT. Scores at or above block trigger auto-block, scores from review up to block enter manual review, and lower scores are approved. Preserve full cutoff precision. The exact fitted model is local and reproducible via the command above. Check observed review and false-block rates before enabling automated actions.
