"""Descriptive numbers quoted in the data generation report and data dictionary.

Run from the repository root, after build_raw:
    python -m gen_code.summary_stats
Writes reports/data_generation/summary_stats.json (public numbers) and
data/private/planted_issue_counts.json (kept back until EDA is done).
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config as C
from .validate import RULER_LGBM, TYPES, _features, customers_seen_on_device, time_split


def main() -> None:
    truth = pd.read_parquet("data/private/transactions_truth.parquet")
    raw = pd.read_parquet("data/raw/transactions_raw.parquet")
    log = pd.read_parquet("data/private/quality_issue_log.parquet")
    out = {}

    # --- base data -----------------------------------------------------------
    out["rows_source"] = int(len(truth))
    out["rows_raw"] = int(len(raw))
    out["fraud_rows_source"] = int(truth["isFraud"].sum())
    out["fraud_rate_source"] = round(float(truth["isFraud"].mean()), 5)
    out["rows_by_type"] = truth["type"].value_counts().astype(int).to_dict()
    out["fraud_by_type"] = truth.groupby("type", observed=True)["isFraud"].sum().astype(int).to_dict()
    out["steps"] = [int(truth["step"].min()), int(truth["step"].max())]
    out["flagged_fraud_rows"] = int(truth["isFlaggedFraud"].sum())

    # --- PaySim artefacts --------------------------------------------------------
    tc = truth[truth["type"].isin(["TRANSFER", "CASH_OUT"])]
    drain = tc["amount"] == tc["oldbalanceOrg"]
    cap = tc["amount"] == 1e7
    hour = (tc["step"] - 1) % 24
    night = hour < 6
    out["paysim_artefacts"] = {
        "drain_rows": int(drain.sum()), "drain_fraud": int(tc.loc[drain, "isFraud"].sum()),
        "fraud_total_tc": int(tc["isFraud"].sum()),
        "cap_10m_rows_by_type": tc[cap].groupby("type", observed=True).size().astype(int).to_dict(),
        "cap_10m_fraud_by_type": tc[cap].groupby("type", observed=True)["isFraud"].sum().astype(int).to_dict(),
        "night_rows": int(night.sum()), "night_fraud": int(tc.loc[night, "isFraud"].sum()),
        "night_fraud_rate": round(float(tc.loc[night, "isFraud"].mean()), 4),
        "day_fraud_rate": round(float(tc.loc[~night, "isFraud"].mean()), 5),
        "night_lift": round(float(tc.loc[night, "isFraud"].mean() / tc["isFraud"].mean()), 1),
        "fraud_share_after_step_400": round(float((tc.loc[tc["isFraud"] == 1, "step"] > 400).mean()), 3),
        "zero_amount_rows": int((truth["amount"] == 0).sum()),
    }
    ev_night = (tc["_ts"] // 3600) % 24 < 6
    out["event_hour"] = {
        "night_rows": int(ev_night.sum()), "night_fraud": int(tc.loc[ev_night, "isFraud"].sum()),
        "night_fraud_rate": round(float(tc.loc[ev_night, "isFraud"].mean()), 5),
        "night_lift": round(float(tc.loc[ev_night, "isFraud"].mean() / tc["isFraud"].mean()), 2),
        "night_share_legit": round(float(ev_night[tc["isFraud"] == 0].mean()), 4),
        "night_share_fraud": round(float(ev_night[tc["isFraud"] == 1].mean()), 4),
    }
    # a downstream "this device already had fraud" feature: history over all
    # rows in time order, measured inside TRANSFER and CASH_OUT
    od = truth[["device_id", "_ts", "isFraud", "type", "device_known_days"]].sort_values(
        "_ts", kind="stable")
    prior = (od.groupby("device_id")["isFraud"].cumsum() - od["isFraud"]) > 0
    newdev = od["device_known_days"] == 0
    out["device_prior_fraud"] = {}
    for t in TYPES:
        m = (od["type"] == t).to_numpy()
        yy = od.loc[m, "isFraud"]
        for tag, f in (("any", prior[m]), ("new_device", prior[m] & newdev[m])):
            out["device_prior_fraud"][f"{t}|{tag}"] = {
                "rows": int(f.sum()), "fraud": int(yy[f].sum()),
                "precision": round(float(yy[f].mean()), 4) if f.any() else 0.0,
                "recall": round(float(yy[f].sum() / yy.sum()), 4),
                "lift": round(float(yy[f].mean() / yy.mean()), 1) if f.any() else 0.0,
            }

    # accounts opened during the month have no earlier payee history, so some rows
    # show a first-time payee although the hidden signal is off
    col_new = tc["dest_prior_tx_90d"] == 0
    forced = col_new & ~tc["_sig_new_payee"]
    out["new_payee_forced"] = {
        t: {"rows": int(forced[tc["type"] == t].sum()),
            "share": round(float(forced[tc["type"] == t].mean()), 4)}
        for t in ("TRANSFER", "CASH_OUT")}

    # --- customer layer ------------------------------------------------------------
    per_cust = truth.groupby("customer_id").size()
    young_cust = truth.groupby("customer_id")["account_age_days"].min() < 30
    opened_in = (truth["_account_created"] >= 0).groupby(truth["customer_id"]).first()
    dev_cust = truth.groupby("device_id")["customer_id"].nunique()
    out["customers"] = {
        "customers": int(len(per_cust)),
        "new_accounts_in_window": int(young_cust.sum()),
        "accounts_opened_in_window": int((young_cust & opened_in).sum()),
        "rows_per_customer": {k: float(v) for k, v in per_cust.describe(
            percentiles=[0.5, 0.9, 0.99]).round(1).items()},
        "devices": int(len(dev_cust)),
        "devices_shared_by_2plus_customers": int((dev_cust >= 2).sum()),
        "fraud_customers": int(truth.loc[truth["isFraud"] == 1, "customer_id"].nunique()),
    }
    out["scenario_rows"] = truth["_group"].value_counts().astype(int).to_dict()

    # --- clean value ranges for the dictionary -------------------------------------
    num = ["account_age_days", "device_known_days", "failed_attempts_24h",
           "ip_distance_km", "dest_prior_tx_90d"]
    out["clean_ranges"] = {c: {"min": float(truth[c].min()), "median": float(truth[c].median()),
                               "p99": float(truth[c].quantile(0.99)), "max": float(truth[c].max()),
                               "null_share": round(float(truth[c].isna().mean()), 4)}
                           for c in num}
    out["clean_shares"] = {c: truth[c].value_counts(normalize=True, dropna=False).round(4)
                           .rename(index=lambda x: "<none>" if pd.isna(x) else x).head(15).to_dict()
                           for c in ("channel", "os", "browser", "ip_country", "billing_country")}
    out["billing_province_top"] = truth["billing_province"].value_counts(normalize=True).round(3).head(6).to_dict()

    # --- raw file: what an analyst sees ---------------------------------------------
    out["raw_missing_share"] = raw.isna().mean().round(4)[lambda s: s > 0].to_dict()
    out["raw_distinct"] = {c: int(raw[c].nunique()) for c in
                           ("channel", "os", "browser", "billing_province", "dest_province")}

    # --- why the reference LightGBM uses fixed conservative settings --------------
    # same training set as the reference models: both types together
    dev_customers = customers_seen_on_device(truth)
    d = truth[truth["type"].isin(TYPES)]
    X = _features(d, dev_customers.loc[d.index], amount=True, synthetic=True)
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category")
    y = d["isFraud"].to_numpy()
    tr = time_split(d)
    typ_te = d["type"].to_numpy()[~tr]
    cmp = {}
    for name, params in (("lightgbm_defaults", {}), ("lightgbm_reference", RULER_LGBM)):
        m = lgb.LGBMClassifier(random_state=C.SEED, verbose=-1, **params).fit(X[tr], y[tr])
        p = m.predict_proba(X[~tr])[:, 1]
        k = typ_te == "CASH_OUT"
        cmp[name] = {"auc": round(float(roc_auc_score(y[~tr][k], p[k])), 4),
                     "auc_pr": round(float(average_precision_score(y[~tr][k], p[k])), 4)}
    out["cash_out_amount_plus_context_settings"] = cmp

    Path("reports/data_generation").mkdir(parents=True, exist_ok=True)
    Path("reports/data_generation/summary_stats.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    planted = log.groupby(["issue", "column"]).size().astype(int)
    planted = {f"{i}|{c}": int(v) for (i, c), v in planted.items()}
    Path("data/private/planted_issue_counts.json").write_text(
        json.dumps(planted, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    print(json.dumps(planted, indent=2))


if __name__ == "__main__":
    main()
