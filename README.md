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
- 9 plot images in `reports/eda`.

**Documentation**
- `reports/eda/eda_report.pdf`.

## Data cleaning

The raw and cleaned files are on [Google Drive](https://drive.google.com/drive/folders/1xV3bldgRBkylc76fqqytgYdPB_i4UiKr?usp=sharing): download them into `data/raw/` and `data/clean/`. To rebuild instead, the cleaning needs `data/raw/transactions_raw.parquet` (built above) and is deterministic: it rebuilds the same files from the same raw file.

```bash
# 1. Clean the raw dataset (about 1 minute)
python -m clean_code.clean

# 2. Score the result against the clean version in data/private/ (only after a full build)
python -m clean_code.score
```

**Outputs:**
- `data/clean/transactions_clean.parquet`: one row per transaction, the columns for modelling, plus flags for values missing because something failed.
- `data/clean/paysim_source_columns.parquet`: the PaySim columns that are not features (balances, step, account names, `isFlaggedFraud`), by `transaction_id`, for checks only.
- `data/clean/cleaning_log.parquet`: every changed cell, with the rule and the value before and after.

**Documentation:**
- `docs/data_dictionary.md`, section 5: what the cleaned file changes.
- `reports/data_cleaning/data_cleaning_report.pdf`: the rules, the evidence behind each, before/after comparison and the score; the counts are the JSON files in the same folder.
