"""Build the merged raw dataset.

Run from the repository root:
    python -m t1_data.build_raw

Outputs
    data/raw/transactions_raw.parquet          the raw merged file handed to EDA
    data/raw/transactions_raw_sample.csv       every row of 2% of customers, for a quick look
    data/raw/manifest.json                     row counts, input checksum, seed, library versions
    data/private/transactions_truth.parquet    clean values plus the hidden scenario (kept back)
    data/private/quality_issue_log.parquet     every planted problem, clean vs raw value (kept back)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .generate import build_truth, load_paysim


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()
    try:
        from t1_private.inject import inject
    except ImportError:
        raise SystemExit("The problem-planting step is kept back until Task 2's exploratory "
                         "analysis is done. Download the raw data instead (see README).")

    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "private").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    base = load_paysim()
    print(f"loaded {len(base):,} PaySim rows in {time.time() - t0:.0f}s")

    truth = build_truth(base, seed=args.seed)
    print(f"built truth table in {time.time() - t0:.0f}s")
    truth.to_parquet(out / "private" / "transactions_truth.parquet", index=False)

    raw, log = inject(truth, seed=args.seed + 1)
    print(f"planted {len(log):,} logged changes in {time.time() - t0:.0f}s")
    raw.to_parquet(out / "raw" / "transactions_raw.parquet", index=False)
    log.to_parquet(out / "private" / "quality_issue_log.parquet", index=False)

    rng = np.random.default_rng(args.seed + 2)
    cust = raw["customer_id"].unique()
    keep = set(rng.choice(cust, size=int(len(cust) * 0.02), replace=False))
    sample = raw[raw["customer_id"].isin(keep)]
    sample.to_csv(out / "raw" / "transactions_raw_sample.csv", index=False, encoding="utf-8")

    import lightgbm, pyarrow, sklearn  # noqa: E401  (versions for the manifest)
    manifest = {
        "source": "Kaggle rupakroy/online-payments-fraud-detection-dataset",
        "source_zip_md5": md5(C.KAGGLE_ZIP),
        "seed": args.seed,
        "rows_source": int(len(base)),
        "rows_raw": int(len(raw)),
        "rows_sample": int(len(sample)),
        "customers": int(len(cust)),
        "fraud_rows_raw": int(raw["isFraud"].sum()),
        "logged_changes": int(len(log)),
        "python": platform.python_version(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                     "pyarrow": pyarrow.__version__, "scikit-learn": sklearn.__version__,
                     "lightgbm": lightgbm.__version__},
    }
    (out / "raw" / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
