# Ecommerce_Fraud_Detection

## Task 1: merged raw dataset

**Get the data:** download `transactions_raw.parquet`, `transactions_raw_sample.csv` and `manifest.json` from [Google Drive](https://drive.google.com/drive/folders/1xV3bldgRBkylc76fqqytgYdPB_i4UiKr?usp=sharing) into `data/raw/`. The files are not in the repository (about 0.6 GB).

**Or rebuild them.** The build is deterministic: with the fixed seed (20261204, recorded in `manifest.json`), the same PaySim file and the library versions pinned in `requirements.txt`, it reproduces the files on Drive byte for byte.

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
python -m t1_data.build_raw

# 3. Acceptance checks and report numbers (about 3 minutes each)
python -m t1_data.validate
python -m t1_data.validate --sensitivity
python -m t1_data.summary_stats

# Optional: the same measures on real data
python -m t1_data.ruler_on_ieee path/to/train_transaction.csv path/to/train_identity.csv   # IEEE-CIS
python -m t1_data.realism_baf path/to/Base.csv                                             # BAF (Feedzai)
```

**Outputs:**
- `data/raw/transactions_raw.parquet`: the merged raw dataset.
- `data/raw/transactions_raw_sample.csv`: every transaction of 2% of customers.
- `data/raw/manifest.json`: row counts, input checksum, seed, library versions.
- `data/private/`: the clean version and the log of every planted data-quality problem. The raw file has such problems on purpose, so that the exploratory analysis has real problems to find and the cleaning can be scored against the clean version.

**Documentation:**
- `docs/t1/data_dictionary.md`: the data dictionary.
- `reports/t1/t1_raw_data_report_en.pdf`: the technical report; the check results are the JSON files in the same folder.
