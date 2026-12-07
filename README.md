# Ecommerce_Fraud_Detection

## Task 1: merged raw dataset

**Get the data:** download `transactions_raw.parquet`, `transactions_raw_sample.csv` and `manifest.json` from [Google Drive](https://drive.google.com/drive/folders/1xV3bldgRBkylc76fqqytgYdPB_i4UiKr?usp=sharing) into `data/raw/`. The files are not in the repository (about 0.6 GB).

The raw file contains data-quality problems planted on purpose (the kind real payment logs have), so that the exploratory analysis has real problems to find and the cleaning can be scored against the clean version. The step that plants them, the clean version and the log of every change are kept outside the repository until Task 2's exploratory analysis is done, then added here. Until then, only Task 1 can rebuild the raw file and rerun the checks below (they need those kept-back parts); everyone else uses the download.

```bash
# Python 3.12
python -m venv .venv
.venv/Scripts/activate            # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1. Kaggle base dataset (needs a Kaggle API token)
kaggle datasets download -d rupakroy/online-payments-fraud-detection-dataset -p data/external

# 2. Build the merged raw dataset (about 3 minutes)
python -m t1_data.build_raw

# 3. Acceptance checks and report numbers (about 3 minutes each)
python -m t1_data.validate
python -m t1_data.validate --sensitivity
python -m t1_data.summary_stats

# Optional: try the same reference models on real data (IEEE-CIS, Kaggle "ieee-fraud-detection")
python -m t1_data.ruler_on_ieee path/to/train_transaction.csv path/to/train_identity.csv
```

**Outputs:**
- `data/raw/transactions_raw.parquet`: the merged raw dataset.
- `data/raw/transactions_raw_sample.csv`: every transaction of 2% of customers.
- `data/raw/manifest.json`: row counts, input checksum, seed, library versions.

**Documentation:**
- `docs/t1/data_dictionary.md`: the data dictionary.
- `reports/t1/t1_raw_data_report_en.pdf` and `t1_raw_data_report_vi.pdf`: the technical report (English and Vietnamese); the check results are the JSON files in the same folder.

To rebuild the report after the checks (needs XeLaTeX):

```bash
python -m t1_data.report_numbers   # writes every number of the report from the check results
cd reports/t1 && xelatex t1_raw_data_report_en.tex && xelatex t1_raw_data_report_en.tex
xelatex t1_raw_data_report_vi.tex && xelatex t1_raw_data_report_vi.tex
```
