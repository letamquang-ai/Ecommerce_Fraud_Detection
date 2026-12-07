"""Try the reference models on real data (IEEE-CIS, Vesta) before trusting them.

The same settings as in validate.py: logistic regression with standardised
inputs and LightGBM with the fixed conservative settings, 70/30 time split, no
tuning. Run on (1) contextual columns only, without the amount, the closest
real counterpart of the synthetic layer, (2) the same plus the amount, and
(3) all columns.

Usage (the two CSV files of the Kaggle "ieee-fraud-detection" competition):
    python -m gen_code.ruler_on_ieee path/to/train_transaction.csv path/to/train_identity.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from .validate import RULER_LGBM, scores

# The context columns, without the amount, to compare with the synthetic
# context layer (which also leaves the amount out); the amount is added back
# in a separate run, as on the synthetic side.
CONTEXT = ["ProductCD", "DeviceType", "DeviceInfo", "P_emaildomain",
           "R_emaildomain", "dist1", "dist2", "addr1", "addr2", "card4", "card6", "id_30", "id_31"]


def run(df: pd.DataFrame, cols: list[str]) -> dict:
    y = df["isFraud"].to_numpy()
    order = np.argsort(df["TransactionDT"].to_numpy(), kind="stable")
    train = np.zeros(len(df), dtype=bool)
    train[order[: int(0.7 * len(df))]] = True
    X = df[cols].copy()
    cat = [c for c in cols if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in cols if c not in cat]
    for c in cat:
        X[c] = X[c].astype("string").fillna("<missing>").astype(str)
    out = {}
    Xg = X.copy()
    for c in cat:
        Xg[c] = Xg[c].astype("category")
    gbm = lgb.LGBMClassifier(random_state=C.SEED, verbose=-1, **RULER_LGBM).fit(Xg[train], y[train])
    out["lightgbm"] = scores(y[~train], gbm.predict_proba(Xg[~train])[:, 1])
    Xl = pd.concat([X[num].fillna(-1), X[cat]], axis=1)
    lr = make_pipeline(ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=100), cat)]),
        LogisticRegression(max_iter=2000)).fit(Xl[train], y[train])
    out["logistic_regression"] = scores(y[~train], lr.predict_proba(Xl[~train])[:, 1])
    out["test_base_rate"] = round(float(y[~train].mean()), 5)
    return out


def main() -> None:
    tx = pd.read_csv(sys.argv[1])
    idn = pd.read_csv(sys.argv[2])
    df = tx.merge(idn, on="TransactionID", how="left")
    all_cols = [c for c in df.columns if c not in ("TransactionID", "isFraud", "TransactionDT")]
    res = {"rows": int(len(df)), "fraud_rate": round(float(df["isFraud"].mean()), 5),
           "context_only": run(df, CONTEXT),
           "amount_plus_context": run(df, ["TransactionAmt"] + CONTEXT),
           "all_columns": run(df, all_cols)}
    Path("reports/data_generation").mkdir(parents=True, exist_ok=True)
    Path("reports/data_generation/ruler_on_ieee_cis.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
