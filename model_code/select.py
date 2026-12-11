"""Feature dataset preparation and multi-stage leakage-free feature selection.

Run from repository root:
    python -m model_code.select

Outputs:
    data/features/tc_with_history.parquet          TRANSFER+CASH_OUT rows with causal history + split column
    reports/modeling/split_summary.json            Chronological Train / Val / Test summary
    reports/modeling/feature_selection_results.json Univariate stats, collinearity, group ablations,
                                                   train-gain vs val-permutation importance, and final selection
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from . import config as C
from .features import (
    ALL_ENGINEERED_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_GROUPS,
    FraudFeatureTransformer,
    build_preprocessor,
)
from .history import compute_historical_features
from .metrics import evaluate_by_type
from .split import assign_chronological_splits, chronological_sort_key, summarize_splits

FEATURE_CACHE_PATH = C.DATA_DIR / "features" / "tc_with_history.parquet"

# Reference conservative LightGBM used strictly for ablation & selection (matches the data-generation measuring stick)
SELECTION_LGBM_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "min_child_samples": 200,
    "num_leaves": 31,
    "subsample_for_bin": 200_000,
    "random_state": C.SEED,
    "n_jobs": -1,
    "verbose": -1,
}


def prepare_tc_dataset(
    clean_path: Path = C.CLEAN_DATA_PATH,
    aside_path: Path = C.ASIDE_DATA_PATH,
    cache_path: Path = FEATURE_CACHE_PATH,
    force: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Load cleaned data, compute causal histories across ALL 5 types, filter to TRANSFER+CASH_OUT, and split."""
    if cache_path.exists() and not force:
        df_tc = pd.read_parquet(cache_path)
        summary = summarize_splits(df_tc, df_tc["split"])
        return df_tc, summary

    t0 = time.time()
    print(f"Loading cleaned dataset from {clean_path} ...")
    df_all = pd.read_parquet(clean_path)
    print(f"Loaded {len(df_all):,} rows x {df_all.shape[1]} cols in {time.time() - t0:.1f}s")

    # Verify zero leaky columns in cleaned input
    leaky = sorted(set(df_all.columns) & C.PAYSIM_LEAKY_COLUMNS)
    if leaky:
        raise AssertionError(f"Cleaned dataset unexpectedly contains leaky PaySim columns: {leaky}")

    print("Computing strictly causal customer & device history features across ALL 5 transaction types ...")
    t1 = time.time()
    hist = compute_historical_features(df_all, aside_path=aside_path)
    print(f"Computed {hist.shape[1]} historical features in {time.time() - t1:.1f}s")

    # Filter to fraud-bearing transaction scope (TRANSFER + CASH_OUT) AFTER history computation
    tc_mask = df_all["type"].astype(str).isin(C.FRAUD_TYPES)
    df_tc = pd.concat([df_all.loc[tc_mask].reset_index(drop=True), hist.loc[tc_mask].reset_index(drop=True)], axis=1)

    sort_ts = chronological_sort_key(df_tc, aside_path=aside_path)
    df_tc["split"] = assign_chronological_splits(df_tc, sort_ts)
    summary = summarize_splits(df_tc, df_tc["split"])

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df_tc.to_parquet(cache_path, index=False)
    print(f"Cached {len(df_tc):,} TRANSFER+CASH_OUT rows with history to {cache_path} ({time.time() - t0:.1f}s total)")
    return df_tc, summary


def univariate_and_collinearity_train(
    X_eng_train: pd.DataFrame,
    y_train: np.ndarray,
    tx_type_train: np.ndarray,
) -> dict:
    """Stage 1: Univariate AUC and redundancy screening strictly on Train (0-55%)."""
    num_cols = [c for c in X_eng_train.columns if c not in CATEGORICAL_FEATURES]
    univariate: dict[str, dict] = {}
    for col in num_cols:
        vals = X_eng_train[col].to_numpy(dtype=np.float64)
        ok = ~np.isnan(vals)
        miss_rate = float(1.0 - ok.mean())
        entry: dict[str, float | None] = {"missing_rate": round(miss_rate, 5)}
        for label, mask in (
            ("COMBINED", ok),
            ("TRANSFER", ok & (tx_type_train == "TRANSFER")),
            ("CASH_OUT", ok & (tx_type_train == "CASH_OUT")),
        ):
            if mask.sum() > 100 and y_train[mask].min() != y_train[mask].max():
                auc = roc_auc_score(y_train[mask], vals[mask])
                entry[f"auc_{label}"] = round(float(max(auc, 1.0 - auc)), 4)
            else:
                entry[f"auc_{label}"] = None
        univariate[col] = entry

    # Spearman correlation on a stratified subsample of 100,000 train rows (all fraud + random legit)
    rng = np.random.default_rng(C.SEED)
    fraud_idx = np.flatnonzero(y_train == 1)
    legit_idx = np.flatnonzero(y_train == 0)
    sample_legit = rng.choice(legit_idx, size=min(100_000, len(legit_idx)), replace=False)
    sub_idx = np.concatenate([fraud_idx, sample_legit])
    corr_mat = X_eng_train.iloc[sub_idx][num_cols].corr(method="spearman")

    high_corr_pairs = []
    cols = list(corr_mat.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr_mat.iat[i, j]
            if pd.notna(r) and abs(float(r)) >= 0.85:
                high_corr_pairs.append({
                    "feature_a": cols[i],
                    "feature_b": cols[j],
                    "spearman_r": round(float(r), 4),
                })
    high_corr_pairs.sort(key=lambda d: abs(d["spearman_r"]), reverse=True)

    return {
        "univariate_train_auc": univariate,
        "high_collinearity_pairs_ge_085": high_corr_pairs,
    }


def _fit_eval_feature_subset(
    X_eng_train: pd.DataFrame,
    y_train: np.ndarray,
    X_eng_val: pd.DataFrame,
    y_val: np.ndarray,
    tx_type_val: np.ndarray,
    features: list[str],
    run_logreg: bool = True,
) -> dict:
    """Fit conservative LightGBM (and optionally Logistic Regression) on Train, score on Val."""
    C.assert_no_leaky_columns(features)
    res: dict[str, dict] = {"n_features": len(features)}

    # LightGBM
    pre_gbdt = build_preprocessor(features, mode="gbdt")
    Xtr_g = pre_gbdt.fit_transform(X_eng_train[features])
    Xva_g = pre_gbdt.transform(X_eng_val[features])
    gbm = lgb.LGBMClassifier(**SELECTION_LGBM_PARAMS)
    gbm.fit(Xtr_g, y_train)
    p_gbm = gbm.predict_proba(Xva_g)[:, 1]
    res["n_transformed_gbdt"] = int(Xtr_g.shape[1])
    res["lightgbm_val"] = evaluate_by_type(y_val, p_gbm, tx_type_val)

    if run_logreg:
        pre_lin = build_preprocessor(features, mode="linear")
        Xtr_l = pre_lin.fit_transform(X_eng_train[features])
        Xva_l = pre_lin.transform(X_eng_val[features])
        lr = LogisticRegression(C=1.0, max_iter=500, random_state=C.SEED)
        lr.fit(Xtr_l, y_train)
        p_lr = lr.predict_proba(Xva_l)[:, 1]
        res["n_transformed_linear"] = int(Xtr_l.shape[1])
        res["logreg_val"] = evaluate_by_type(y_val, p_lr, tx_type_val)

    return res


def run_ablation_study(
    X_eng_train: pd.DataFrame,
    y_train: np.ndarray,
    X_eng_val: pd.DataFrame,
    y_val: np.ndarray,
    tx_type_val: np.ndarray,
) -> dict:
    """Stage 2: Progressive feature-group ablation on Validation (55-70%)."""
    g = FEATURE_GROUPS
    configs = {
        "A0_amount_only": g["transaction_amount"],
        "A1_core_context": (
            g["transaction_amount"]
            + g["core_context_numeric"]
            + g["core_context_flags"]
            + g["core_context_categorical"]
            + g["missing_flags"]
        ),
        "A2_plus_time_of_day": (
            g["transaction_amount"]
            + g["core_context_numeric"]
            + g["core_context_flags"]
            + g["core_context_categorical"]
            + g["missing_flags"]
            + g["time_of_day"]
        ),
        "A3_plus_device_sharing": (
            g["transaction_amount"]
            + g["core_context_numeric"]
            + g["core_context_flags"]
            + g["core_context_categorical"]
            + g["missing_flags"]
            + g["time_of_day"]
            + g["device_sharing"]
        ),
        "A4_plus_behavioral_history": (
            g["transaction_amount"]
            + g["core_context_numeric"]
            + g["core_context_flags"]
            + g["core_context_categorical"]
            + g["missing_flags"]
            + g["time_of_day"]
            + g["device_sharing"]
            + g["behavioral_history"]
        ),
        "A5_plus_interactions": (
            g["transaction_amount"]
            + g["core_context_numeric"]
            + g["core_context_flags"]
            + g["core_context_categorical"]
            + g["missing_flags"]
            + g["time_of_day"]
            + g["device_sharing"]
            + g["behavioral_history"]
            + g["risk_interactions"]
        ),
        "A6_full_with_high_card_geo": list(ALL_ENGINEERED_FEATURES),
    }

    out = {}
    for name, feats in configs.items():
        t0 = time.time()
        out[name] = _fit_eval_feature_subset(
            X_eng_train, y_train, X_eng_val, y_val, tx_type_val, feats, run_logreg=True
        )
        out[name]["features"] = feats
        lgb_c = out[name]["lightgbm_val"]["COMBINED"]
        lr_c = out[name]["logreg_val"]["COMBINED"]
        print(
            f"  [Ablation {name:28s}] ({len(feats):2d} feats, {time.time() - t0:4.1f}s) "
            f"LGBM Val PR-AUC={lgb_c['auc_pr']:.5f} ROC={lgb_c['roc_auc']:.5f} | "
            f"LR Val PR-AUC={lr_c['auc_pr']:.5f} ROC={lr_c['roc_auc']:.5f}"
        )
    return out


def val_permutation_importance(
    X_eng_train: pd.DataFrame,
    y_train: np.ndarray,
    X_eng_val: pd.DataFrame,
    y_val: np.ndarray,
    features: list[str],
    n_repeats: int = 5,
) -> list[dict]:
    """Stage 3: Contrast LightGBM Train Gain vs. Validation Permutation Importance.

    Permutes each engineered feature at the logical feature level (all OHE columns
    for a categorical feature are permuted jointly with the same row index).
    """
    pre = build_preprocessor(features, mode="gbdt")
    Xtr = pre.fit_transform(X_eng_train[features])
    Xva = pre.transform(X_eng_val[features])

    gbm = lgb.LGBMClassifier(**SELECTION_LGBM_PARAMS)
    gbm.fit(Xtr, y_train)

    base_p = gbm.predict_proba(Xva)[:, 1]
    base_pr = float(average_precision_score(y_val, base_p))
    base_roc = float(roc_auc_score(y_val, base_p))

    # Map each engineered feature -> its transformed column names
    out_cols = list(Xva.columns)
    gain_raw = gbm.booster_.feature_importance(importance_type="gain")
    gain_total = float(gain_raw.sum()) or 1.0
    col_to_gain = {c: float(g) / gain_total for c, g in zip(out_cols, gain_raw)}

    feat_to_cols: dict[str, list[str]] = {}
    for f in features:
        if f in out_cols:
            feat_to_cols[f] = [f]
        else:
            # OneHotEncoder prefixes with "<col>_"
            matched = [c for c in out_cols if c.startswith(f"{f}_")]
            feat_to_cols[f] = matched

    rng = np.random.default_rng(C.SEED)
    n_val = len(Xva)
    X_work = Xva.copy()

    rows = []
    for f in features:
        cols = feat_to_cols[f]
        if not cols:
            continue
        gain_share = sum(col_to_gain.get(c, 0.0) for c in cols)
        pr_drops = []
        roc_drops = []
        orig_vals = {c: X_work[c].to_numpy(copy=True) for c in cols}
        for _ in range(n_repeats):
            perm = rng.permutation(n_val)
            for c in cols:
                X_work[c] = orig_vals[c][perm]
            p_perm = gbm.predict_proba(X_work)[:, 1]
            pr_drops.append(base_pr - float(average_precision_score(y_val, p_perm)))
            roc_drops.append(base_roc - float(roc_auc_score(y_val, p_perm)))
        for c in cols:
            X_work[c] = orig_vals[c]

        rows.append({
            "feature": f,
            "train_gain_share": round(gain_share, 5),
            "val_perm_pr_auc_drop_mean": round(float(np.mean(pr_drops)), 6),
            "val_perm_pr_auc_drop_std": round(float(np.std(pr_drops)), 6),
            "val_perm_roc_auc_drop_mean": round(float(np.mean(roc_drops)), 6),
            "val_perm_roc_auc_drop_std": round(float(np.std(roc_drops)), 6),
        })

    rows.sort(key=lambda d: d["val_perm_pr_auc_drop_mean"], reverse=True)
    return rows


def choose_selected_features(
    perm_rows: list[dict],
    X_eng_train: pd.DataFrame,
    y_train: np.ndarray,
    X_eng_val: pd.DataFrame,
    y_val: np.ndarray,
    tx_type_val: np.ndarray,
) -> dict:
    """Stage 4: Select clean, generalizable feature set based on Val evidence + domain design.

    Compares candidate pruned feature sets on Validation to verify zero degradation
    while eliminating overfitting/noise features (such as high-cardinality provinces
    and redundant collinear transformations).
    """
    g = FEATURE_GROUPS

    # Candidate 1: Core context + time_of_day + device_sharing + risk_interactions (NO noisy geo, NO noisy history)
    cand_compact_core = (
        g["transaction_amount"]
        + g["core_context_numeric"]
        + g["core_context_flags"]
        + g["core_context_categorical"]
        + g["missing_flags"]
        + g["time_of_day"]
        + g["device_sharing"]
        + g["risk_interactions"]
    )

    # Candidate 2: Core + key interpretable behavioral signals required by brief (velocity 24h + time-since-last + amount ratio)
    cand_with_key_velocity = cand_compact_core + [
        "cust_tx_count_24h",
        "log_cust_secs_since_last_tx",
        "cust_amount_log_ratio",
    ]

    # Candidate 3: Strictly positive Val permutation importance (PR-AUC drop > 0 OR ROC-AUC drop > 0.0002),
    # excluding high-cardinality raw provinces/countries that don't generalize beyond mismatch/foreign flags
    positive_perm = [
        r["feature"]
        for r in perm_rows
        if (r["val_perm_pr_auc_drop_mean"] > 0.0 or r["val_perm_roc_auc_drop_mean"] > 0.0002)
        and r["feature"] not in g["high_card_geo"]
    ]
    # Keep essential schema core (`type`, `log_amount`, `province_mismatch`, `is_new_device`) if present
    for must in ("type", "log_amount", "log_amount_x_cash_out", "province_mismatch", "is_new_device", "is_new_payee"):
        if must not in positive_perm:
            positive_perm.append(must)
    # Preserve canonical order from ALL_ENGINEERED_FEATURES
    cand_perm_pruned = [f for f in ALL_ENGINEERED_FEATURES if f in positive_perm]

    # Candidate 4: Pure compact core without redundant raw/flag duplicates (keep non-redundant core + interactions)
    # Remove redundant linear-duplicate categoricals if already encoded cleanly? Keep channel/os/browser (only 12 OHE cols)
    # Drop `event_hour` raw? No, trees like `event_hour` directly while linear models like sin/cos + is_night!
    candidates = {
        "S1_core_time_device_interactions": cand_compact_core,
        "S2_plus_key_velocity_recency": cand_with_key_velocity,
        "S3_val_permutation_pruned": cand_perm_pruned,
    }

    evals = {}
    for name, feats in candidates.items():
        t0 = time.time()
        evals[name] = _fit_eval_feature_subset(
            X_eng_train, y_train, X_eng_val, y_val, tx_type_val, feats, run_logreg=True
        )
        evals[name]["features"] = feats
        lgb_c = evals[name]["lightgbm_val"]["COMBINED"]
        lr_c = evals[name]["logreg_val"]["COMBINED"]
        print(
            f"  [Candidate {name:34s}] ({len(feats):2d} feats, {time.time() - t0:4.1f}s) "
            f"LGBM Val PR-AUC={lgb_c['auc_pr']:.5f} ROC={lgb_c['roc_auc']:.5f} | "
            f"LR Val PR-AUC={lr_c['auc_pr']:.5f} ROC={lr_c['roc_auc']:.5f}"
        )

    # Pick the candidate with the best Validation LGBM Combined AUC-PR (tie-breaking on fewer features / ROC-AUC)
    best_name = max(
        evals,
        key=lambda k: (
            evals[k]["lightgbm_val"]["COMBINED"]["auc_pr"],
            evals[k]["lightgbm_val"]["COMBINED"]["roc_auc"],
            -len(evals[k]["features"]),
        ),
    )
    selected = evals[best_name]["features"]
    dropped = [f for f in ALL_ENGINEERED_FEATURES if f not in selected]

    return {
        "candidate_evaluations": evals,
        "chosen_candidate": best_name,
        "selected_features": selected,
        "dropped_features": dropped,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Feature preparation and multi-stage feature selection.")
    ap.add_argument("--force-cache", action="store_true", help="Recompute historical features cache.")
    ap.add_argument("--perm-repeats", type=int, default=5, help="Permutation repeats on Val.")
    args = ap.parse_args()

    t0 = time.time()
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df_tc, split_summary = prepare_tc_dataset(force=args.force_cache)
    (C.REPORTS_DIR / "split_summary.json").write_text(
        json.dumps(split_summary, indent=2), encoding="utf-8"
    )
    print("\nChronological Split Summary (TRANSFER + CASH_OUT):")
    for k, v in split_summary.items():
        print(
            f"  {k:5s}: {v['rows']:9,d} rows ({v['share']*100:5.1f}%), "
            f"fraud={v['fraud']:5,d} ({v['fraud_rate']*100:.4f}%), "
            f"window=[{v['event_time_min']} .. {v['event_time_max']}]"
        )

    tr_mask = (df_tc["split"] == "train").to_numpy()
    va_mask = (df_tc["split"] == "val").to_numpy()

    print("\nEngineering full candidate feature matrix on Train and Val ...")
    eng = FraudFeatureTransformer(selected_features=ALL_ENGINEERED_FEATURES, normalize_inputs=False)
    X_eng_train = eng.fit_transform(df_tc.loc[tr_mask])
    X_eng_val = eng.transform(df_tc.loc[va_mask])
    y_train = df_tc.loc[tr_mask, "isFraud"].to_numpy(dtype=np.int32)
    y_val = df_tc.loc[va_mask, "isFraud"].to_numpy(dtype=np.int32)
    tx_type_train = df_tc.loc[tr_mask, "type"].astype(str).to_numpy()
    tx_type_val = df_tc.loc[va_mask, "type"].astype(str).to_numpy()
    print(f"Engineered {X_eng_train.shape[1]} candidate features in {time.time() - t0:.1f}s")

    print("\nStage 1: Univariate AUC & collinearity screening (Train only) ...")
    stage1 = univariate_and_collinearity_train(X_eng_train, y_train, tx_type_train)
    print(f"Found {len(stage1['high_collinearity_pairs_ge_085'])} collinear pairs (|Spearman r| >= 0.85)")

    print("\nStage 2: Incremental Feature-Group Ablation Study (Train -> Val) ...")
    stage2 = run_ablation_study(X_eng_train, y_train, X_eng_val, y_val, tx_type_val)

    print(f"\nStage 3: Validation Permutation Importance ({args.perm_repeats} repeats on Val) ...")
    stage3 = val_permutation_importance(
        X_eng_train, y_train, X_eng_val, y_val, ALL_ENGINEERED_FEATURES, n_repeats=args.perm_repeats
    )
    print("  Top 10 features by Val Permutation PR-AUC drop:")
    for r in stage3[:10]:
        print(
            f"    {r['feature']:30s} gain={r['train_gain_share']:.4f}  "
            f"val_pr_drop={r['val_perm_pr_auc_drop_mean']:+.6f}  "
            f"val_roc_drop={r['val_perm_roc_auc_drop_mean']:+.6f}"
        )
    print("  Bottom 10 features (noise / overfitting candidates):")
    for r in stage3[-10:]:
        print(
            f"    {r['feature']:30s} gain={r['train_gain_share']:.4f}  "
            f"val_pr_drop={r['val_perm_pr_auc_drop_mean']:+.6f}  "
            f"val_roc_drop={r['val_perm_roc_auc_drop_mean']:+.6f}"
        )

    print("\nStage 4: Evaluating pruned feature candidates on Val ...")
    stage4 = choose_selected_features(stage3, X_eng_train, y_train, X_eng_val, y_val, tx_type_val)
    print(
        f"\nChosen feature set: {stage4['chosen_candidate']} "
        f"({len(stage4['selected_features'])} selected, {len(stage4['dropped_features'])} dropped)"
    )

    results = {
        "split_summary": split_summary,
        "feature_groups": FEATURE_GROUPS,
        "total_candidate_features": len(ALL_ENGINEERED_FEATURES),
        "stage1_univariate_collinearity": stage1,
        "stage2_ablation": stage2,
        "stage3_permutation_importance": stage3,
        "stage4_selection": stage4,
    }
    out_path = C.REPORTS_DIR / "feature_selection_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved feature selection results to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
