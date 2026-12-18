# Ecommerce Fraud Detection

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
- `amount_distribution.png`: distribution of transaction amounts.
- `candidate_signal_lift.png`: lift of candidate fraud signals compared with the baseline fraud rate.
- `fraud_rate_by_browser.png`: fraud rate for each browser.
- `fraud_rate_by_channel.png`: fraud rate for each transaction channel.
- `fraud_rate_by_hour.png`: fraud rate by hour of day.
- `fraud_rate_by_os.png`: fraud rate for each operating system.
- `fraud_rate_province_mismatch.png`: fraud rate for transactions with and without a province mismatch.
- `missing_values_by_column.png`: missing values in each dataset column.
- `volume_and_fraud_rate_by_type.png`: transaction volume and fraud rate for each transaction type.

**Documentation**
- `reports/eda/eda_report.pdf`: report for everything found in the data and problems to be handled by data cleaning.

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

The evaluation pipeline reuses the feature list, tuning parameters and chronological split from **Feature Engineering & Model Development** (run that first). All resampling, cost evaluation and threshold selection code lives in `eval_code/`. Run from the repository root:

```bash
# 1. Compare imbalance-handling variants and select the model and thresholds (builds the history cache if absent)
python -m eval_code.experiment

# 2. Run evaluation tests
python -m unittest eval_code.test_evaluation

# 3. Review the generated tables and figures on evaluation.ipynb
jupyter lab
```

No baseline prediction files or trained models are required. The experiment checks split summaries against the modeling report. Rebuild the history cache after changing inputs.

**Outputs:**
- `models/evaluation/pipeline.joblib`: exact fitted model for deployment (local, reproducible with step 1).
- `models/evaluation/policy.json`: paired `thresholds` object for review and block decisions.
- `data/evaluation/`: local intermediate models and validation scores.
- `reports/evaluation/`: generated tables and figures, read by the notebook.

**Documentation:**
- `docs/model_evaluation.md`: team guide with metric definitions and API integration.
- `reports/evaluation/decision_memo.md`: recommendation and limitations.# Ecommerce Fraud Detection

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

The evaluation pipeline reuses the feature list, tuning parameters and chronological split from **Feature Engineering & Model Development** (run that first). All resampling, cost evaluation and threshold selection code lives in `eval_code/`. Run from the repository root:

```bash
# 1. Compare imbalance-handling variants and select the model and thresholds (builds the history cache if absent)
python -m eval_code.experiment

# 2. Run evaluation tests
python -m unittest eval_code.test_evaluation

# 3. Review the generated tables and figures on evaluation.ipynb
jupyter lab
```

No baseline prediction files or trained models are required. The experiment checks split summaries against the modeling report. Rebuild the history cache after changing inputs.

**Outputs:**
- `models/evaluation/pipeline.joblib`: exact fitted model for deployment (local, reproducible with step 1).
- `models/evaluation/policy.json`: paired `thresholds` object for review and block decisions.
- `data/evaluation/`: local intermediate models and validation scores.
- `reports/evaluation/`: generated tables and figures, read by the notebook.

**Documentation:**
- `docs/model_evaluation.md`: team guide with metric definitions and API integration.
- `reports/evaluation/decision_memo.md`: recommendation and limitations.

## Deployment & Monitoring

**Live:** [review queue and monitoring dashboard](https://ecommerce-fraud-review.onrender.com) and [scoring API](https://ecommerce-fraud-api.onrender.com/docs). Both sleep when unused, so the first visit can take a minute or two.

The scoring API and the analyst demo run from `deploy_code/bundle/`, which is committed: the final model, its paired thresholds, the drift reference and 120 held-out demo payments. They need neither the dataset nor a training run.

```bash
# Run the API (docs at http://localhost:8000/docs) and, in a second terminal, the demo
pip install -r deploy_code/requirements.txt
uvicorn deploy_code.api:app --port 8000
FRAUD_API_URL=http://localhost:8000 streamlit run deploy_code/streamlit_app.py
```

Without `FRAUD_API_URL` the demo scores payments itself with the same model. To rebuild the bundle and the monitoring results, run the steps above first, then:

```bash
# 1. Collect the model, thresholds, drift reference and demo payments
python -m deploy_code.build_bundle

# 2. Replay the held-out period day by day, apply the triggers, then test them on simulated failures
python -m monitor_code.run
python -m monitor_code.stress

# 3. Evidently report, in its own environment because Evidently 0.7 does not support pandas 3
python -m venv .venvs/evidently
.venvs/evidently/bin/pip install -r requirements-evidently.txt
.venvs/evidently/bin/python monitor_code/evidently_report.py

# 4. Tests
python -m unittest deploy_code.test_deploy monitor_code.test_monitoring
```

**Outputs:**
- `deploy_code/bundle/`: what the live services load. `manifest.json` holds checksums, and the API refuses to start if the model and thresholds do not match it.
- `reports/monitoring/`: daily drift, rolling precision and recall, the action per day, the stress test and `evidently_drift_report.html` (download it and open it in a browser).

**Documentation:**
- `docs/deployment_and_monitoring.md`: API reference, hosting steps, monitoring results and retraining triggers.
- `reports/deployment/deployment_monitoring_report.pdf`: the report section on this task, with its LaTeX source in the same folder.
