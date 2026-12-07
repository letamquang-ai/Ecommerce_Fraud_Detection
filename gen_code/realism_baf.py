"""Compare the generated signals with real fraud data (BAF, Feedzai, NeurIPS 2022).

BAF holds one million real-world-like bank account applications, with fraud
labels and session context. Measured on its whole base file with the same rules
the acceptance checks use on the generated data:
  - lift of every value of a discrete column with at least MIN_SUPPORT rows;
  - AUC of every column on its own (numeric columns as they are; categorical
    columns by the fraud rate of each value learnt on months 0-5 and scored on
    months 6-7, the split the BAF authors use);
  - lift of the BAF fields closest to two generated signals: a foreign request
    (foreign IP) and a device used with two or more e-mail addresses in eight
    weeks (shared device).
The night-time lift of IEEE-CIS card-not-present payments, from which the
generated hour of day is calibrated, is added from the hourly profile in config.

Usage (Base.csv of the Kaggle dataset "sgpjesus/bank-account-fraud-dataset-neurips-2022"):
    python -m gen_code.realism_baf path/to/Base.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as C
from .validate import MIN_SUPPORT

# not features: the time index, and a column that is constant in the base file
SKIP = ("month", "device_fraud_count")


def run(path: str) -> dict:
    b = pd.read_csv(path)
    y = b["fraud_bool"].to_numpy()
    base = float(y.mean())
    train = (b["month"] < 6).to_numpy()
    cols = [c for c in b.columns if c not in SKIP and c != "fraud_bool"]

    auc, lift = {}, {}
    for c in cols:
        x = b[c]
        if pd.api.types.is_numeric_dtype(x):
            a = roc_auc_score(y, x.to_numpy(float))
        else:
            v = x.astype("string").fillna("<missing>").to_numpy()
            rate = pd.Series(y[train]).groupby(v[train]).mean()
            s = pd.Series(v[~train]).map(rate).fillna(y[train].mean()).to_numpy()
            a = roc_auc_score(y[~train], s)
        auc[c] = round(float(max(a, 1 - a)), 4)
        if not pd.api.types.is_numeric_dtype(x) or x.nunique() <= 50:
            t = pd.DataFrame({"v": x.to_numpy(), "y": y}).groupby("v")["y"].agg(["size", "mean"])
            t = t[t["size"] >= MIN_SUPPORT]
            lift[c] = round(float(t["mean"].max() / base), 3)

    def binary_lift(mask: np.ndarray) -> dict:
        return {"rows": int(mask.sum()), "lift": round(float(y[mask].mean() / base), 3)}

    h = np.array(C.EVENT_HOUR_LEGIT, float)
    r = np.array(C.EVENT_HOUR_FRAUD_RATIO, float)
    night = (h[:6] * r[:6]).sum() / h[:6].sum() / ((h * r).sum() / h.sum())

    a = pd.Series(auc).sort_values(ascending=False)
    l = pd.Series(lift).sort_values(ascending=False)
    return {
        "rows": int(len(b)), "base_rate": round(base, 5), "columns": len(cols),
        "matched": {
            "ip_foreign": binary_lift(b["foreign_request"].to_numpy() == 1),
            "shared_device": binary_lift(b["device_distinct_emails_8w"].to_numpy() >= 2),
        },
        "ieee_night_lift": round(float(night), 3),
        "single_auc": {"max": float(a.iloc[0]), "max_column": a.index[0],
                       "median": round(float(a.median()), 4), "all": a.to_dict()},
        "value_lift": {"max": float(l.iloc[0]), "max_column": l.index[0],
                       "columns_over_5": int((l > 5).sum()), "all": l.to_dict()},
    }


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    res = run(sys.argv[1])
    Path("reports/data_generation/realism_baf.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("matched", "ieee_night_lift")}, indent=2))


if __name__ == "__main__":
    main()
