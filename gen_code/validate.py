"""Acceptance checks for the merged dataset.

Run from the repository root, after build_raw:
    python -m t1_data.validate                 # main dataset
    python -m t1_data.validate --sensitivity   # rebuild with 30% first-time payees and re-check

All fraud happens in TRANSFER and CASH_OUT, so every check is made inside each
of those two types separately.

Ceiling (no field may give the label away)
    every synthetic yes/no signal and every category value with at least
    MIN_SUPPORT rows: lift <= 5 and precision < 5%; every single field: AUC <= 0.75.
Floor (the synthetic fields must carry real, learnable information)
    a) a fixed reference model using only the synthetic fields clearly beats
       chance: AUC-PR at least 1.5x the base rate and AUC at least 0.05 above 0.5;
    b) the best possible score from the hidden signals (the "theoretical
       ceiling", computed exactly from the generating probabilities) sits inside
       the range public datasets show: AUC 0.75-0.92, and 35-75% of fraud caught
       at a 5% false-alarm rate;
    c) the reference LightGBM gets within 0.03 AUC of that theoretical ceiling;
    d) adding per-device and per-customer history from earlier rows (counts,
       shares of TRANSFER / CASH_OUT, new payees, new devices, time since the
       previous row) does not take LightGBM past the theoretical ceiling: which
       rows share a device or a customer carries nothing beyond the signals.
Device sharing is counted in time order: a row only sees the customers that
used its device up to that moment.
The reference models never see PaySim columns that carry simulator artefacts:
balances (amount equals the old balance in 98% of fraud), step and its hour (fraud
is spread evenly over time while legitimate volume is not), the redrawn event hour,
and amount (fraud is
capped at exactly 10,000,000, a value no legitimate CASH_OUT has). Amount is
added back only in an informational comparison.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C

TYPES = ["TRANSFER", "CASH_OUT"]
MIN_SUPPORT = 1000
LIMITS = {"lift": 5.0, "precision": 0.05, "auc_single": 0.75,
          "floor_aucpr_ratio": 1.5, "floor_auc_gain": 0.05,
          "band_auc": (0.75, 0.92), "band_tpr5": (0.35, 0.75), "gap_to_ceiling": 0.03,
          "history_slack_auc": 0.005, "history_slack_aucpr": 1.05}

NUMERIC = ["account_age_days", "device_known_days", "failed_attempts_24h",
           "ip_distance_km", "dest_prior_tx_90d"]
CATEGORICAL = ["channel", "os", "browser", "ip_country", "billing_country",
               "billing_province", "dest_province"]


# ---------------------------------------------------------------------------
def tpr_at_fpr(y, s, fpr_max=0.05):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_max, fpr, tpr))


def scores(y, s):
    return {"auc": round(float(roc_auc_score(y, s)), 4),
            "auc_pr": round(float(average_precision_score(y, s)), 4),
            "tpr_at_5pct_fpr": round(tpr_at_fpr(y, s), 4)}


def time_split(df: pd.DataFrame, frac: float = 0.7):
    """First 70% of rows in time order train, the rest test."""
    order = np.argsort(df["_ts"].to_numpy(), kind="stable")
    cut = int(len(df) * frac)
    train = np.zeros(len(df), dtype=bool)
    train[order[:cut]] = True
    return train


def _prov_mismatch(df: pd.DataFrame) -> pd.Series:
    """Counterparty province differs from a known billing province (customers
    billed abroad have no billing province, so no comparison is made)."""
    dp = df["dest_province"].astype(object)
    bp = df["billing_province"].astype(object)
    return dp.notna() & bp.notna() & (dp != bp)


def customers_seen_on_device(df: pd.DataFrame) -> pd.Series:
    """Distinct customers seen on the row's device up to and including the row,
    in time order: what a live system knows when it scores the row."""
    o = df[["device_id", "customer_id", "_ts"]].sort_values("_ts", kind="stable")
    first = ~o.duplicated(["device_id", "customer_id"])
    return first.groupby(o["device_id"]).cumsum().reindex(df.index)


def history_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Per-device and per-customer history from earlier rows only, built from
    the columns alone (no labels): how many earlier rows, how many of them were
    TRANSFER / CASH_OUT, to a new payee, on a new device, and the time since the
    customer's previous row."""
    o = df.sort_values("_ts", kind="stable")
    one = pd.Series(1.0, index=o.index)
    tc = o["type"].astype(str).isin(TYPES).astype(float)
    np_ = (o["dest_prior_tx_90d"] == 0).astype(float)
    nd = (o["device_known_days"] == 0).astype(float)
    out = pd.DataFrame(index=o.index)
    for key, tag in (("device_id", "dev"), ("customer_id", "cust")):
        g = o[key]
        n = one.groupby(g).cumsum() - 1
        out[f"{tag}_prior_rows"] = n
        for name, v in (("tc", tc), ("new_payee", np_), ("new_device", nd)):
            out[f"{tag}_prior_{name}_share"] = ((v.groupby(g).cumsum() - v) / n).where(n > 0)
    out["cust_secs_since_last"] = o.groupby("customer_id")["_ts"].diff()
    seen = ~o.duplicated(["customer_id", "device_id"])
    out["cust_devices_so_far"] = seen.astype(float).groupby(o["customer_id"]).cumsum()
    return out.reindex(df.index)


def derived_signals(df: pd.DataFrame, dev_customers: pd.Series) -> pd.DataFrame:
    """Yes/no signals as a downstream analyst could compute them from the columns."""
    return pd.DataFrame({
        "young_account": df["account_age_days"] < 30,
        "new_device": df["device_known_days"] == 0,
        "web": df["channel"] == "web",
        "android_app": (df["channel"] == "app") & (df["os"] == "Android"),
        "prov_mismatch": _prov_mismatch(df),
        "failed_ge1": df["failed_attempts_24h"] >= 1,
        "ip_foreign": df["ip_country"] != df["billing_country"],
        "ip_dist_gt500": df["ip_distance_km"] > 500,
        "shared_device": dev_customers >= 2,
        "new_payee": df["dest_prior_tx_90d"] == 0,
        "night": (df["_ts"] // 3600) % 24 < 6,
    }, index=df.index)


def binary_stats(flag: np.ndarray, y: np.ndarray) -> dict:
    base = y.mean()
    k = flag.sum()
    prec = y[flag].mean() if k else 0.0
    p1, p0 = flag[y == 1].mean(), flag[y == 0].mean()
    return {"flagged": int(k), "precision": round(float(prec), 5),
            "lift": round(float(prec / base), 3) if k else 0.0,
            "recall": round(float(p1), 4),
            "auc": round(float(0.5 + abs(p1 - p0) / 2), 4)}


# ---------------------------------------------------------------------------
def ceiling_checks(df: pd.DataFrame, sig: pd.DataFrame) -> dict:
    res = {}
    for t in TYPES:
        m = (df["type"] == t).to_numpy()
        y = df.loc[m, "isFraud"].to_numpy()
        train = time_split(df[m])
        r = {"rows": int(m.sum()), "fraud": int(y.sum()),
             "base_rate": round(float(y.mean()), 5), "signals": {}, "numeric_auc": {},
             "category_auc": {}, "category_values_over_limit": []}
        for s in sig.columns:
            r["signals"][s] = binary_stats(sig.loc[m, s].to_numpy(bool), y)
        for col in NUMERIC:
            v = df.loc[m, col].to_numpy(dtype=float)
            ok = ~np.isnan(v)
            if ok.sum() and y[ok].min() != y[ok].max():
                a = roc_auc_score(y[ok], v[ok])
                r["numeric_auc"][col] = round(float(max(a, 1 - a)), 4)
        for col in CATEGORICAL:
            v = df.loc[m, col].astype("string").fillna("<missing>").to_numpy()
            # fraud rate per value learnt on the train part, scored on the test part
            rate = pd.Series(y[train]).groupby(v[train]).mean()
            s_test = pd.Series(v[~train]).map(rate).fillna(y[train].mean()).to_numpy()
            a = roc_auc_score(y[~train], s_test)
            r["category_auc"][col] = round(float(max(a, 1 - a)), 4)
            tab = pd.DataFrame({"v": v, "y": y}).groupby("v")["y"].agg(["size", "mean"])
            tab = tab[tab["size"] >= MIN_SUPPORT]
            bad = tab[(tab["mean"] / y.mean() > LIMITS["lift"]) | (tab["mean"] >= LIMITS["precision"])]
            for val, row in bad.iterrows():
                r["category_values_over_limit"].append(
                    {"column": col, "value": val, "rows": int(row["size"]),
                     "lift": round(float(row["mean"] / y.mean()), 2)})
            r.setdefault("category_max_lift", {})[col] = round(float(tab["mean"].max() / y.mean()), 3)
        # combinations of two and three signals
        combos = {}
        cols = list(sig.columns)
        for k in (2, 3):
            best = None
            for c in itertools.combinations(cols, k):
                f = np.logical_and.reduce([sig.loc[m, x].to_numpy(bool) for x in c])
                if f.sum() < MIN_SUPPORT:
                    continue
                st = binary_stats(f, y)
                if best is None or st["lift"] > best["lift"]:
                    best = {"signals": list(c), **st}
            combos[f"best_{k}"] = best
        r["combinations"] = combos
        # victim-level view: keep only the first fraud row of each customer
        fr = df.loc[m]
        fy = pd.Series(y, index=fr.index)
        o = fr["_ts"].sort_values(kind="stable").index
        dup = fr.loc[o, "customer_id"].where(fy.loc[o] == 1).duplicated() & (fy.loc[o] == 1)
        first = ~dup.reindex(fr.index).to_numpy()
        yy = y[first]
        r["first_fraud_per_customer_lift"] = {
            s: binary_stats(sig.loc[m, s].to_numpy(bool)[first], yy)["lift"]
            for s in sig.columns}
        res[t] = r
    return res


# ---------------------------------------------------------------------------
def theoretical_ceiling(df: pd.DataFrame, table: dict[str, np.ndarray]) -> dict:
    """Best achievable ranking from the nine hidden signals: the exact
    probability of fraud given the signals, from the generating tables
    (signals are drawn independently within a scenario). A signal that leaves
    no trace in the columns of a row is left out of that row's score: the
    phone's OS on web sessions (the OS shown is the browser's), and the
    province comparison for customers billed abroad. Scored on the same test
    part as the reference models (one time split of both types together)."""
    res = {}
    P = np.clip(np.stack([table[s] for s in C.SIGNALS], axis=1), 1e-9, 1 - 1e-9)
    gi = {g: i for i, g in enumerate(C.GROUPS)}
    both = df[df["type"].isin(TYPES)]
    test_all = pd.Series(~time_split(both), index=both.index)
    for t, fmix in (("TRANSFER", C.FRAUD_TRANSFER_MIX), ("CASH_OUT", C.FRAUD_CASHOUT_MIX)):
        d = both[both["type"] == t]
        y = d["isFraud"].to_numpy()
        test = test_all.loc[d.index].to_numpy()
        X = np.stack([d[f"_sig_{s}"].to_numpy(bool) for s in C.SIGNALS], axis=1)[test]
        seen = np.ones_like(X)
        seen[:, C.SIGNALS.index("android")] = ~d["_sig_web"].to_numpy(bool)[test]
        seen[:, C.SIGNALS.index("prov_mismatch")] = d["billing_province"].notna().to_numpy()[test]

        def loglik(mix):
            parts = [np.log(w) + (seen * (X * np.log(P[gi[g]]) + ~X * np.log(1 - P[gi[g]]))).sum(1)
                     for g, w in mix.items()]
            return np.logaddexp.reduce(np.stack(parts), axis=0)

        score = loglik(fmix) - loglik(C.LEGIT_MIX)
        res[t] = scores(y[test], score)
    return res


RULER_LGBM = {"n_estimators": 300, "learning_rate": 0.05, "min_child_samples": 200}


def _features(df: pd.DataFrame, dev_customers: pd.Series, amount: bool,
              synthetic: bool) -> pd.DataFrame:
    X = pd.DataFrame({"type": df["type"].astype(str)}, index=df.index)
    if amount:
        X["log_amount"] = np.log1p(df["amount"])
        # amount works in opposite directions in the two types; a linear model
        # needs the interaction to see that
        X["log_amount_cash_out"] = X["log_amount"] * (X["type"] == "CASH_OUT")
    if synthetic:
        for col in NUMERIC:
            X[col] = df[col].astype(float)
        for col in ("channel", "os", "browser", "ip_country", "billing_country"):
            X[col] = df[col].astype("string").fillna("<missing>").astype(str)
        X["prov_mismatch"] = _prov_mismatch(df).astype(int)
        X["customers_on_device"] = dev_customers.astype(float)
    return X


def reference_models(df: pd.DataFrame, dev_customers: pd.Series, seed: int,
                     hist: pd.DataFrame | None = None) -> dict:
    """The fixed measuring stick: logistic regression (scikit-learn defaults,
    standardised inputs) and LightGBM with fixed conservative settings, trained
    on both types together, 70/30 time split, no tuning."""
    import lightgbm as lgb

    d = df[df["type"].isin(TYPES)]
    y = d["isFraud"].to_numpy()
    train = time_split(d)
    typ_test = d["type"].to_numpy()[~train]
    res = {"test_base_rate": {t: round(float(y[~train][typ_test == t].mean()), 5) for t in TYPES}}
    feature_sets = {"context_only": (False, True), "amount_only": (True, False),
                    "amount_plus_context": (True, True)}
    for tag, (amount, synthetic) in feature_sets.items():
        X = _features(d, dev_customers.loc[d.index], amount, synthetic)
        cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        num = [c for c in X.columns if c not in cat]

        Xl = pd.concat([X[num].fillna(-1), X[cat]], axis=1)
        steps = [("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=100), cat)]
        if num:
            steps.insert(0, ("num", StandardScaler(), num))
        lr = make_pipeline(ColumnTransformer(steps), LogisticRegression(max_iter=2000))
        lr.fit(Xl[train], y[train])
        p_lr = lr.predict_proba(Xl[~train])[:, 1]

        Xg = X.copy()
        for c in cat:
            Xg[c] = Xg[c].astype("category")
        gbm = lgb.LGBMClassifier(random_state=seed, verbose=-1, **RULER_LGBM)
        gbm.fit(Xg[train], y[train])
        p_gbm = gbm.predict_proba(Xg[~train])[:, 1]

        for name, p in (("logistic_regression", p_lr), ("lightgbm", p_gbm)):
            res.setdefault(name, {})[tag] = {
                t: scores(y[~train][typ_test == t], p[typ_test == t]) for t in TYPES}
    # for the record only: which columns carry PaySim's artefacts (LightGBM, same settings)
    typ = d["type"].astype(str).astype("category")
    step_hour = (d["step"] - 1) % 24
    event_hour = (d["_ts"] // 3600) % 24
    ctx = _features(d, dev_customers.loc[d.index], True, True)
    for c in ctx.columns:
        if not pd.api.types.is_numeric_dtype(ctx[c]):
            ctx[c] = ctx[c].astype("category")
    variants = {
        "amount_context_event_hour": ctx.assign(event_hour=event_hour),
        # the raw step counter is left out: as a pure time index it makes the
        # score depend on the random seed, while its hour is the actual leak
        "paysim_no_balances": pd.DataFrame({"type": typ, "amount": d["amount"],
                                            "step_hour": step_hour}),
        "paysim_pre_tx_balances": pd.DataFrame({"type": typ, "amount": d["amount"],
                                                "oldbalanceOrg": d["oldbalanceOrg"],
                                                "oldbalanceDest": d["oldbalanceDest"]}),
        "paysim_columns": pd.DataFrame({
            "type": typ, "amount": d["amount"], "oldbalanceOrg": d["oldbalanceOrg"],
            "newbalanceOrig": d["newbalanceOrig"], "oldbalanceDest": d["oldbalanceDest"],
            "newbalanceDest": d["newbalanceDest"], "step_hour": step_hour}),
    }
    if hist is not None:
        # context plus per-device and per-customer history from earlier rows:
        # must not get past the theoretical ceiling (check d)
        cx = _features(d, dev_customers.loc[d.index], False, True)
        for c in cx.columns:
            if not pd.api.types.is_numeric_dtype(cx[c]):
                cx[c] = cx[c].astype("category")
        variants["context_plus_history"] = pd.concat([cx, hist.loc[d.index]], axis=1)
    res["column_variants_lightgbm"] = {}
    for tag, X in variants.items():
        gbm = lgb.LGBMClassifier(random_state=seed, verbose=-1, **RULER_LGBM).fit(X[train], y[train])
        p = gbm.predict_proba(X[~train])[:, 1]
        res["column_variants_lightgbm"][tag] = {
            t: scores(y[~train][typ_test == t], p[typ_test == t]) for t in TYPES}
    res["paysim_columns_lightgbm"] = res["column_variants_lightgbm"]["paysim_columns"]
    return res


def floor_checks(models: dict, ceiling: dict) -> dict:
    out = {}
    g = models["lightgbm"]["context_only"]
    h = models.get("column_variants_lightgbm", {}).get("context_plus_history")
    for t in TYPES:
        w, base, c = g[t], models["test_base_rate"][t], ceiling[t]
        out[t] = {
            "a_aucpr_over_base_rate": round(w["auc_pr"] / base, 2),
            "a_auc_over_chance": round(w["auc"] - 0.5, 4),
            "a_pass": bool(w["auc_pr"] / base >= LIMITS["floor_aucpr_ratio"]
                           and w["auc"] - 0.5 >= LIMITS["floor_auc_gain"]),
            "b_ceiling_auc": c["auc"], "b_ceiling_tpr5": c["tpr_at_5pct_fpr"],
            "b_pass": bool(LIMITS["band_auc"][0] <= c["auc"] <= LIMITS["band_auc"][1]
                           and LIMITS["band_tpr5"][0] <= c["tpr_at_5pct_fpr"] <= LIMITS["band_tpr5"][1]),
            "c_gap": round(c["auc"] - w["auc"], 4),
            "c_pass": bool(c["auc"] - w["auc"] <= LIMITS["gap_to_ceiling"]),
        }
        if h is not None:
            out[t].update({
                "d_history_auc": h[t]["auc"], "d_history_auc_pr": h[t]["auc_pr"],
                "d_pass": bool(h[t]["auc"] <= c["auc"] + LIMITS["history_slack_auc"]
                               and h[t]["auc_pr"] <= c["auc_pr"] * LIMITS["history_slack_aucpr"]),
            })
    return out


def ceiling_pass(ceil: dict) -> dict:
    out = {}
    for t, r in ceil.items():
        sig_ok = all(v["lift"] <= LIMITS["lift"] and v["precision"] < LIMITS["precision"]
                     and v["auc"] <= LIMITS["auc_single"] for v in r["signals"].values())
        num_ok = all(a <= LIMITS["auc_single"] for a in r["numeric_auc"].values())
        cat_ok = (all(a <= LIMITS["auc_single"] for a in r["category_auc"].values())
                  and not r["category_values_over_limit"])
        out[t] = {"signals": sig_ok, "numeric_fields": num_ok, "category_fields": cat_ok}
    return out


def quality_issue_balance(raw_log: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Planted problems must hit fraud and legitimate rows at the same rate.
    Compared inside TRANSFER and CASH_OUT (where all fraud is), among rows where
    the column has a value to damage. The planting itself never reads the label,
    so any gap is either chance or a time effect (the counter outage falls in
    hours where legitimate volume is high and fraud is spread evenly)."""
    t = truth[truth["type"].isin(TYPES)].set_index("transaction_id")
    out = {}
    for (issue, col), g in raw_log.groupby(["issue", "column"]):
        elig = t if col == "*" else t[t[col].notna()]
        hit = elig.index.isin(g["transaction_id"].to_numpy())
        y = elig["isFraud"].to_numpy() == 1
        if not hit.any():
            continue
        out[f"{issue}|{col}"] = {
            "fraud_hit": int(hit[y].sum()), "fraud_eligible": int(y.sum()),
            "legit_hit": int(hit[~y].sum()), "legit_eligible": int((~y).sum()),
            "rate_fraud": round(float(hit[y].mean()), 5),
            "rate_legit": round(float(hit[~y].mean()), 5)}
    return out


# ---------------------------------------------------------------------------
def run(truth: pd.DataFrame, seed: int, log: pd.DataFrame | None,
        new_payee_l0: float | None = None) -> dict:
    from .generate import signal_table
    t0 = time.time()
    dev_customers = customers_seen_on_device(truth)
    hist = history_aggregates(truth)
    print(f"history features {time.time() - t0:.0f}s")
    d = truth[truth["type"].isin(TYPES)]
    sig = derived_signals(d, dev_customers.loc[d.index])
    ceil = ceiling_checks(d, sig)
    print(f"ceiling checks {time.time() - t0:.0f}s")
    theo = theoretical_ceiling(d, signal_table(new_payee_l0))
    models = reference_models(truth, dev_customers, seed, hist)
    print(f"reference models {time.time() - t0:.0f}s")
    out = {"limits": LIMITS, "ceiling": ceil, "ceiling_pass": ceiling_pass(ceil),
           "theoretical_ceiling": theo, "reference_models": models,
           "floor": floor_checks(models, theo)}
    if log is not None:
        out["quality_issue_balance"] = quality_issue_balance(log, truth)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports/data_generation")
    ap.add_argument("--sensitivity", action="store_true")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)

    if args.sensitivity:
        from .generate import build_truth, load_paysim
        truth = build_truth(load_paysim(), seed=C.SEED, new_payee_l0=C.NEW_PAYEE_SENSITIVITY)
        res = run(truth, C.SEED, None, C.NEW_PAYEE_SENSITIVITY)
        res["new_payee_legit_base_rate"] = C.NEW_PAYEE_SENSITIVITY
        name = "validation_sensitivity_new_payee_30.json"
    else:
        truth = pd.read_parquet(Path(args.data) / "private" / "transactions_truth.parquet")
        log = pd.read_parquet(Path(args.data) / "private" / "quality_issue_log.parquet")
        res = run(truth, C.SEED, log)
        name = "validation_results.json"
        # the per-issue balance names every planted problem: kept back with the
        # answer key until Task 2's exploratory analysis is done
        (Path(args.data) / "private" / "quality_issue_balance.json").write_text(
            json.dumps(res.pop("quality_issue_balance"), indent=2, ensure_ascii=False),
            encoding="utf-8")
    (Path(args.out) / name).write_text(json.dumps(res, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    print(json.dumps({"ceiling_pass": res["ceiling_pass"], "floor": res["floor"],
                      "theoretical_ceiling": res["theoretical_ceiling"]}, indent=2))


if __name__ == "__main__":
    main()
