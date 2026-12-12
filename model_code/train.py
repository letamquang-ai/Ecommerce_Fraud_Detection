"""Model Development — Hyperparameter Tuning, Imbalance Comparison, Final Refit & Sensitivity Checks.

Run from repository root (after `python -m model_code.select`):
    python -m model_code.train

Trains and compares four model families on the chronologically split dataset:
    1. Logistic Regression (L2-regularized linear baseline)
    2. Random Forest (depth/leaf-regularized ensemble, lightweight for free-tier hosting)
    3. LightGBM (histogram gradient boosted trees)
    4. XGBoost (depth-regularized histogram gradient boosted trees)

Workflow (strictly zero leakage):
    - Feature selection results loaded from `reports/modeling/feature_selection_results.json`.
    - All hyperparameter tuning and imbalance weighting comparisons (natural prior vs.
      balanced class weights) fit strictly on Train (0-55%) and select on Val (55-70%).
    - Test (70-100%) is NEVER touched during selection or tuning.
    - Final pipelines are refitted on Train + Val (0-70%) with locked hyperparameters
      and evaluated once on held-out Test (70-100%).
    - Sensitivity checks report Test metrics:
        (a) full Test set (TRANSFER, CASH_OUT, COMBINED)
        (b) excluding PaySim exact 10,000,000 cap & 0-amount artefact rows
        (c) context-only models (without amount) vs. the data-generation theoretical ceiling
    - Exports lightweight `.joblib` pipelines to `models/` (for API deployment) and
      out-of-sample Val & Test prediction parquets to `data/predictions/` (for threshold & cost evaluation).
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from . import config as C
from .features import FraudFeatureTransformer, build_feature_pipeline, build_preprocessor
from .inference import FraudModelScorer
from .metrics import evaluate_by_type
from .select import FEATURE_CACHE_PATH, prepare_tc_dataset


def _load_selected_features(selection_path: Path) -> list[str]:
    if not selection_path.exists():
        raise FileNotFoundError(
            f"{selection_path} not found. Run `python -m model_code.select` first."
        )
    data = json.loads(selection_path.read_text(encoding="utf-8"))
    feats = data["stage4_selection"]["selected_features"]
    C.assert_no_leaky_columns(feats)
    return feats


# ---------------------------------------------------------------------------
# Model tuning routines (strictly Train 0-55% -> Val 55-70%)
# ---------------------------------------------------------------------------
def tune_logreg(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    typ_va: np.ndarray,
) -> dict[str, Any]:
    trials = []
    grid = [
        {"name": "default_C1_natural", "C": 1.0, "class_weight": None},
        {"name": "C0.01_natural", "C": 0.01, "class_weight": None},
        {"name": "C0.1_natural", "C": 0.1, "class_weight": None},
        {"name": "C5.0_natural", "C": 5.0, "class_weight": None},
        {"name": "C0.1_balanced", "C": 0.1, "class_weight": "balanced"},
        {"name": "C1.0_balanced", "C": 1.0, "class_weight": "balanced"},
    ]
    best_nat_score = -1.0
    best_bal_score = -1.0
    best_nat_params = None
    best_bal_params = None
    best_nat_val_p = None
    best_bal_val_p = None

    for cfg in grid:
        t0 = time.time()
        clf = LogisticRegression(
            C=cfg["C"],
            class_weight=cfg["class_weight"],
            solver="lbfgs",
            max_iter=1000,
            random_state=C.SEED,
        )
        clf.fit(X_tr, y_tr)
        p_va = clf.predict_proba(X_va)[:, 1]
        m = evaluate_by_type(y_va, p_va, typ_va)
        rec = {
            "trial": cfg["name"],
            "params": {"C": cfg["C"], "class_weight": cfg["class_weight"], "max_iter": 1000},
            "fit_seconds": round(time.time() - t0, 2),
            "val_metrics": m,
        }
        trials.append(rec)
        score = m["COMBINED"]["auc_pr"]
        print(
            f"  [LogReg {cfg['name']:20s}] {rec['fit_seconds']:5.1f}s | "
            f"Val PR-AUC={score:.5f} ROC={m['COMBINED']['roc_auc']:.5f} "
            f"(T={m['TRANSFER']['auc_pr']:.4f}, CO={m['CASH_OUT']['auc_pr']:.4f}) "
            f"Brier={m['COMBINED']['brier_score']:.5f}"
        )
        if cfg["class_weight"] is None and score > best_nat_score:
            best_nat_score = score
            best_nat_params = rec["params"]
            best_nat_val_p = p_va
        if cfg["class_weight"] == "balanced" and score > best_bal_score:
            best_bal_score = score
            best_bal_params = rec["params"]
            best_bal_val_p = p_va

    # Pick winner by Val Combined AUC-PR; only switch away from calibrated natural prior
    # if class weighting yields a meaningful (>5% relative) PR-AUC gain (keeps probabilities calibrated).
    use_balanced = best_bal_score > best_nat_score * 1.05
    best_params = best_bal_params if use_balanced else best_nat_params
    return {
        "trials": trials,
        "default_trial": trials[0],
        "best_natural_params": best_nat_params,
        "best_balanced_params": best_bal_params,
        "chosen_params": best_params,
        "chosen_imbalance_mode": "balanced" if use_balanced else "natural",
        "val_prob_natural": best_nat_val_p,
        "val_prob_balanced": best_bal_val_p,
    }


def tune_random_forest(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    typ_va: np.ndarray,
) -> dict[str, Any]:
    """Tune lightweight Random Forest configurations suitable for free-tier hosting."""
    trials = []
    # Keep max_depth <= 14 and min_samples_leaf >= 30 so serialized model stays lightweight (<10 MB)
    # and does not memorize minority-class noise on 1.5M+ rows.
    grid = [
        {
            "name": "baseline_shallow_natural",
            "n_estimators": 100,
            "max_depth": 10,
            "min_samples_leaf": 10,
            "max_features": "sqrt",
            "max_samples": 0.4,
            "class_weight": None,
        },
        {
            "name": "d12_leaf50_natural",
            "n_estimators": 150,
            "max_depth": 12,
            "min_samples_leaf": 50,
            "max_features": "sqrt",
            "max_samples": 0.5,
            "class_weight": None,
        },
        {
            "name": "d14_leaf100_natural",
            "n_estimators": 180,
            "max_depth": 14,
            "min_samples_leaf": 100,
            "max_features": 0.4,
            "max_samples": 0.5,
            "class_weight": None,
        },
        {
            "name": "d14_leaf200_natural",
            "n_estimators": 180,
            "max_depth": 14,
            "min_samples_leaf": 200,
            "max_features": 0.5,
            "max_samples": 0.5,
            "class_weight": None,
        },
        {
            "name": "d12_leaf100_balanced",
            "n_estimators": 150,
            "max_depth": 12,
            "min_samples_leaf": 100,
            "max_features": "sqrt",
            "max_samples": 0.5,
            "class_weight": "balanced_subsample",
        },
        {
            "name": "d14_leaf200_balanced",
            "n_estimators": 180,
            "max_depth": 14,
            "min_samples_leaf": 200,
            "max_features": 0.4,
            "max_samples": 0.5,
            "class_weight": "balanced_subsample",
        },
    ]

    best_nat_score = -1.0
    best_bal_score = -1.0
    best_nat_params = None
    best_bal_params = None
    best_nat_val_p = None
    best_bal_val_p = None

    for cfg in grid:
        t0 = time.time()
        params = {k: v for k, v in cfg.items() if k != "name"}
        clf = RandomForestClassifier(random_state=C.SEED, n_jobs=-1, **params)
        clf.fit(X_tr, y_tr)
        p_va = clf.predict_proba(X_va)[:, 1]
        m = evaluate_by_type(y_va, p_va, typ_va)
        rec = {
            "trial": cfg["name"],
            "params": params,
            "fit_seconds": round(time.time() - t0, 2),
            "val_metrics": m,
        }
        trials.append(rec)
        score = m["COMBINED"]["auc_pr"]
        print(
            f"  [RF     {cfg['name']:24s}] {rec['fit_seconds']:5.1f}s | "
            f"Val PR-AUC={score:.5f} ROC={m['COMBINED']['roc_auc']:.5f} "
            f"(T={m['TRANSFER']['auc_pr']:.4f}, CO={m['CASH_OUT']['auc_pr']:.4f}) "
            f"Brier={m['COMBINED']['brier_score']:.5f}"
        )
        if params["class_weight"] is None and score > best_nat_score:
            best_nat_score = score
            best_nat_params = params
            best_nat_val_p = p_va
        if params["class_weight"] is not None and score > best_bal_score:
            best_bal_score = score
            best_bal_params = params
            best_bal_val_p = p_va

    use_balanced = best_bal_score > best_nat_score * 1.05
    best_params = best_bal_params if use_balanced else best_nat_params
    return {
        "trials": trials,
        "default_trial": trials[0],
        "best_natural_params": best_nat_params,
        "best_balanced_params": best_bal_params,
        "chosen_params": best_params,
        "chosen_imbalance_mode": "balanced" if use_balanced else "natural",
        "val_prob_natural": best_nat_val_p,
        "val_prob_balanced": best_bal_val_p,
    }


def tune_lightgbm(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    typ_va: np.ndarray,
) -> dict[str, Any]:
    """Compare library defaults vs. regularized tuned LightGBM + class-weight comparison."""
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    trials = []

    # 1. Library defaults (known from data-generation benchmarks to overfit 0.1-0.3% fraud)
    t0 = time.time()
    clf_def = lgb.LGBMClassifier(random_state=C.SEED, n_jobs=-1, verbose=-1)
    clf_def.fit(X_tr, y_tr)
    p_def = clf_def.predict_proba(X_va)[:, 1]
    m_def = evaluate_by_type(y_va, p_def, typ_va)
    def_rec = {
        "trial": "library_defaults",
        "params": {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "num_leaves": 31,
            "min_child_samples": 20,
            "scale_pos_weight": 1.0,
        },
        "best_iteration": 100,
        "fit_seconds": round(time.time() - t0, 2),
        "val_metrics": m_def,
    }
    trials.append(def_rec)
    print(
        f"  [LGBM   {'library_defaults':28s}] {def_rec['fit_seconds']:5.1f}s | "
        f"Val PR-AUC={m_def['COMBINED']['auc_pr']:.5f} ROC={m_def['COMBINED']['roc_auc']:.5f} "
        f"(T={m_def['TRANSFER']['auc_pr']:.4f}, CO={m_def['CASH_OUT']['auc_pr']:.4f})"
    )

    grid = [
        {
            "name": "ref_leaves31_mcs200_lr05",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 200,
            "subsample": 0.9,
            "subsample_freq": 1,
            "colsample_bytree": 0.9,
            "reg_lambda": 5.0,
            "scale_pos_weight": 1.0,
        },
        {
            "name": "leaves15_mcs200_lr05_l2_10",
            "learning_rate": 0.05,
            "num_leaves": 15,
            "min_child_samples": 200,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "reg_lambda": 10.0,
            "scale_pos_weight": 1.0,
        },
        {
            "name": "leaves31_mcs400_lr03_l2_10",
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 400,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "reg_lambda": 10.0,
            "scale_pos_weight": 1.0,
        },
        {
            "name": "leaves63_mcs400_lr03_l2_20",
            "learning_rate": 0.03,
            "num_leaves": 63,
            "min_child_samples": 400,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.80,
            "reg_lambda": 20.0,
            "scale_pos_weight": 1.0,
        },
        {
            "name": "leaves31_mcs150_lr03_l2_5",
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 150,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "reg_lambda": 5.0,
            "scale_pos_weight": 1.0,
        },
        {
            "name": "leaves31_mcs200_lr03_spw20",
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 200,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "reg_lambda": 10.0,
            "boost_from_average": False,
            "scale_pos_weight": 20.0,
        },
        {
            "name": "leaves15_mcs400_lr03_balanced",
            "learning_rate": 0.03,
            "num_leaves": 15,
            "min_child_samples": 400,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "reg_lambda": 20.0,
            "boost_from_average": False,
            "scale_pos_weight": round(pos_weight, 2),
        },
    ]

    best_nat_score = -1.0
    best_bal_score = -1.0
    best_nat_params = None
    best_bal_params = None
    best_nat_val_p = None
    best_bal_val_p = None

    for cfg in grid:
        t0 = time.time()
        params = {k: v for k, v in cfg.items() if k != "name"}
        is_weighted = params["scale_pos_weight"] > 1.0
        es_metric = "auc" if is_weighted else "binary_logloss"
        clf = lgb.LGBMClassifier(
            n_estimators=1200,
            metric=es_metric,
            random_state=C.SEED,
            n_jobs=-1,
            verbose=-1,
            **params,
        )
        # Use smooth binary_logloss for natural prior; use AUC with first_metric_only=True
        # and boost_from_average=False for weighted models so unweighted logloss shift does
        # not trigger premature stopping at iteration 1.
        clf.fit(
            X_tr,
            y_tr,
            eval_X=X_va,
            eval_y=y_va,
            eval_metric=es_metric,
            callbacks=[lgb.early_stopping(stopping_rounds=50, first_metric_only=True, verbose=False)],
        )
        best_iter = int(clf.best_iteration_ or 300)
        p_va = clf.predict_proba(X_va)[:, 1]
        m = evaluate_by_type(y_va, p_va, typ_va)
        final_params = {**params, "n_estimators": best_iter}
        rec = {
            "trial": cfg["name"],
            "params": final_params,
            "best_iteration": best_iter,
            "fit_seconds": round(time.time() - t0, 2),
            "val_metrics": m,
        }
        trials.append(rec)
        score = m["COMBINED"]["auc_pr"]
        print(
            f"  [LGBM   {cfg['name']:28s}] {rec['fit_seconds']:5.1f}s (iter={best_iter:3d}) | "
            f"Val PR-AUC={score:.5f} ROC={m['COMBINED']['roc_auc']:.5f} "
            f"(T={m['TRANSFER']['auc_pr']:.4f}, CO={m['CASH_OUT']['auc_pr']:.4f}) "
            f"Brier={m['COMBINED']['brier_score']:.5f}"
        )
        if params["scale_pos_weight"] == 1.0 and score > best_nat_score:
            best_nat_score = score
            best_nat_params = final_params
            best_nat_val_p = p_va
        if params["scale_pos_weight"] > 1.0 and score > best_bal_score:
            best_bal_score = score
            best_bal_params = final_params
            best_bal_val_p = p_va

    use_balanced = best_bal_score > best_nat_score * 1.05
    best_params = best_bal_params if use_balanced else best_nat_params
    return {
        "trials": trials,
        "default_trial": def_rec,
        "best_natural_params": best_nat_params,
        "best_balanced_params": best_bal_params,
        "chosen_params": best_params,
        "chosen_imbalance_mode": "balanced" if use_balanced else "natural",
        "val_prob_natural": best_nat_val_p,
        "val_prob_balanced": best_bal_val_p,
    }


def tune_xgboost(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    typ_va: np.ndarray,
) -> dict[str, Any]:
    """Compare library defaults vs. regularized tuned XGBoost (CPU hist for free-tier portability)."""
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    trials = []

    # 1. Library defaults
    t0 = time.time()
    clf_def = xgb.XGBClassifier(
        tree_method="hist",
        device="cpu",
        random_state=C.SEED,
        n_jobs=-1,
        eval_metric="aucpr",
    )
    clf_def.fit(X_tr, y_tr)
    p_def = clf_def.predict_proba(X_va)[:, 1]
    m_def = evaluate_by_type(y_va, p_def, typ_va)
    def_rec = {
        "trial": "library_defaults",
        "params": {
            "n_estimators": 100,
            "learning_rate": 0.3,
            "max_depth": 6,
            "min_child_weight": 1,
            "scale_pos_weight": 1.0,
        },
        "best_iteration": 100,
        "fit_seconds": round(time.time() - t0, 2),
        "val_metrics": m_def,
    }
    trials.append(def_rec)
    print(
        f"  [XGB    {'library_defaults':28s}] {def_rec['fit_seconds']:5.1f}s | "
        f"Val PR-AUC={m_def['COMBINED']['auc_pr']:.5f} ROC={m_def['COMBINED']['roc_auc']:.5f} "
        f"(T={m_def['TRANSFER']['auc_pr']:.4f}, CO={m_def['CASH_OUT']['auc_pr']:.4f})"
    )

    grid = [
        {
            "name": "d4_mcw20_lr05_l2_10",
            "learning_rate": 0.05,
            "max_depth": 4,
            "min_child_weight": 20,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_lambda": 10.0,
            "scale_pos_weight": 1.0,
        },
        {
            "name": "d5_mcw20_lr03_l2_10",
            "learning_rate": 0.03,
            "max_depth": 5,
            "min_child_weight": 20,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_lambda": 10.0,
            "scale_pos_weight": 1.0,
        },
        {
            "name": "d6_mcw50_lr03_l2_20",
            "learning_rate": 0.03,
            "max_depth": 6,
            "min_child_weight": 50,
            "subsample": 0.85,
            "colsample_bytree": 0.80,
            "reg_lambda": 20.0,
            "scale_pos_weight": 1.0,
        },
        {
            "name": "d5_mcw5_lr03_l2_10",
            "learning_rate": 0.03,
            "max_depth": 5,
            "min_child_weight": 5,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_lambda": 10.0,
            "scale_pos_weight": 1.0,
        },
        {
            "name": "d5_mcw20_lr05_spw20",
            "learning_rate": 0.05,
            "max_depth": 5,
            "min_child_weight": 20,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_lambda": 10.0,
            "max_delta_step": 1.0,
            "scale_pos_weight": 20.0,
        },
        {
            "name": "d4_mcw50_lr03_balanced",
            "learning_rate": 0.03,
            "max_depth": 4,
            "min_child_weight": 50,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_lambda": 20.0,
            "max_delta_step": 1.0,
            "scale_pos_weight": round(pos_weight, 2),
        },
    ]

    best_nat_score = -1.0
    best_bal_score = -1.0
    best_nat_params = None
    best_bal_params = None
    best_nat_val_p = None
    best_bal_val_p = None

    for cfg in grid:
        t0 = time.time()
        params = {k: v for k, v in cfg.items() if k != "name"}
        es_metric = "logloss" if params["scale_pos_weight"] == 1.0 else "auc"
        clf = xgb.XGBClassifier(
            n_estimators=1200,
            tree_method="hist",
            device="cpu",
            early_stopping_rounds=50,
            eval_metric=es_metric,
            random_state=C.SEED,
            n_jobs=-1,
            **params,
        )
        clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        best_iter = int((clf.best_iteration + 1) if clf.best_iteration is not None else 300)
        p_va = clf.predict_proba(X_va)[:, 1]
        m = evaluate_by_type(y_va, p_va, typ_va)
        final_params = {**params, "n_estimators": best_iter}
        rec = {
            "trial": cfg["name"],
            "params": final_params,
            "best_iteration": best_iter,
            "fit_seconds": round(time.time() - t0, 2),
            "val_metrics": m,
        }
        trials.append(rec)
        score = m["COMBINED"]["auc_pr"]
        print(
            f"  [XGB    {cfg['name']:28s}] {rec['fit_seconds']:5.1f}s (iter={best_iter:3d}) | "
            f"Val PR-AUC={score:.5f} ROC={m['COMBINED']['roc_auc']:.5f} "
            f"(T={m['TRANSFER']['auc_pr']:.4f}, CO={m['CASH_OUT']['auc_pr']:.4f}) "
            f"Brier={m['COMBINED']['brier_score']:.5f}"
        )
        if params["scale_pos_weight"] == 1.0 and score > best_nat_score:
            best_nat_score = score
            best_nat_params = final_params
            best_nat_val_p = p_va
        if params["scale_pos_weight"] > 1.0 and score > best_bal_score:
            best_bal_score = score
            best_bal_params = final_params
            best_bal_val_p = p_va

    use_balanced = best_bal_score > best_nat_score * 1.05
    best_params = best_bal_params if use_balanced else best_nat_params
    return {
        "trials": trials,
        "default_trial": def_rec,
        "best_natural_params": best_nat_params,
        "best_balanced_params": best_bal_params,
        "chosen_params": best_params,
        "chosen_imbalance_mode": "balanced" if use_balanced else "natural",
        "val_prob_natural": best_nat_val_p,
        "val_prob_balanced": best_bal_val_p,
    }


def _build_full_pipeline(
    model_key: str,
    params: dict[str, Any],
    selected_features: list[str],
    include_amount: bool = True,
) -> Pipeline:
    if model_key == "logreg":
        mode = "linear"
        clf = LogisticRegression(solver="lbfgs", random_state=C.SEED, **params)
    elif model_key == "random_forest":
        mode = "rf"
        clf = RandomForestClassifier(random_state=C.SEED, n_jobs=-1, **params)
    elif model_key == "lightgbm":
        mode = "gbdt"
        clf = lgb.LGBMClassifier(random_state=C.SEED, n_jobs=-1, verbose=-1, **params)
    elif model_key == "xgboost":
        mode = "gbdt"
        clf = xgb.XGBClassifier(
            tree_method="hist",
            device="cpu",
            eval_metric="aucpr",
            random_state=C.SEED,
            n_jobs=-1,
            **params,
        )
    else:
        raise ValueError(f"Unknown model_key: {model_key}")

    feats = list(selected_features)
    if not include_amount:
        feats = [f for f in feats if f not in {"log_amount", "log_amount_x_cash_out", "cust_amount_log_ratio"}]

    return Pipeline([
        (
            "engineer",
            FraudFeatureTransformer(
                selected_features=feats,
                include_amount=include_amount,
                normalize_inputs=False,
            ),
        ),
        ("preprocess", build_preprocessor(feats, mode=mode)),
        ("model", clf),
    ])


def _benchmark_single_tx_latency(model_path: Path, sample_records: list[dict], n_warmup: int = 10) -> dict:
    scorer = FraudModelScorer.from_path(model_path)
    for rec in sample_records[:n_warmup]:
        scorer.score_transaction(rec, precomputed_history={c: np.nan for c in C.HISTORY_COLUMNS})
    latencies = []
    for rec in sample_records:
        res = scorer.score_transaction(rec, precomputed_history={c: np.nan for c in C.HISTORY_COLUMNS})
        latencies.append(res["latency_ms"])
    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "n_calls": len(sample_records),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train, tune, evaluate, and export fraud detection models.")
    ap.add_argument("--selection", default=str(C.REPORTS_DIR / "feature_selection_results.json"))
    args = ap.parse_args()

    t_all = time.time()
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    C.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    selected_features = _load_selected_features(Path(args.selection))
    print(f"Loaded {len(selected_features)} selected features: {selected_features}")

    df_tc, split_summary = prepare_tc_dataset(cache_path=FEATURE_CACHE_PATH, force=False)
    tr_mask = (df_tc["split"] == "train").to_numpy()
    va_mask = (df_tc["split"] == "val").to_numpy()
    trva_mask = tr_mask | va_mask
    te_mask = (df_tc["split"] == "test").to_numpy()

    y_tr = df_tc.loc[tr_mask, "isFraud"].to_numpy(dtype=np.int32)
    y_va = df_tc.loc[va_mask, "isFraud"].to_numpy(dtype=np.int32)
    y_trva = df_tc.loc[trva_mask, "isFraud"].to_numpy(dtype=np.int32)
    y_te = df_tc.loc[te_mask, "isFraud"].to_numpy(dtype=np.int32)

    typ_va = df_tc.loc[va_mask, "type"].astype(str).to_numpy()
    typ_te = df_tc.loc[te_mask, "type"].astype(str).to_numpy()

    # Pre-transform Train and Val once per preprocessor mode for fast tuning
    print("\nPrecomputing engineered & preprocessed Train (0-55%) and Val (55-70%) matrices ...")
    eng = FraudFeatureTransformer(selected_features=selected_features, normalize_inputs=False)
    X_eng_tr = eng.fit_transform(df_tc.loc[tr_mask])
    X_eng_va = eng.transform(df_tc.loc[va_mask])

    pre_lin = build_preprocessor(selected_features, mode="linear")
    X_lin_tr = pre_lin.fit_transform(X_eng_tr)
    X_lin_va = pre_lin.transform(X_eng_va)

    pre_rf = build_preprocessor(selected_features, mode="rf")
    X_rf_tr = pre_rf.fit_transform(X_eng_tr)
    X_rf_va = pre_rf.transform(X_eng_va)

    pre_gbdt = build_preprocessor(selected_features, mode="gbdt")
    X_gbdt_tr = pre_gbdt.fit_transform(X_eng_tr)
    X_gbdt_va = pre_gbdt.transform(X_eng_va)

    print(
        f"Matrices ready: linear={X_lin_tr.shape}, rf={X_rf_tr.shape}, gbdt={X_gbdt_tr.shape} "
        f"({time.time() - t_all:.1f}s)"
    )

    # ------------------------------------------------------------------
    # 1. Hyperparameter tuning + imbalance comparison on Val (55-70%)
    # ------------------------------------------------------------------
    print("\n=== Tuning Model 1/4: Logistic Regression ===")
    res_lr = tune_logreg(X_lin_tr, y_tr, X_lin_va, y_va, typ_va)

    print("\n=== Tuning Model 2/4: Random Forest ===")
    res_rf = tune_random_forest(X_rf_tr, y_tr, X_rf_va, y_va, typ_va)

    print("\n=== Tuning Model 3/4: LightGBM ===")
    res_lgb = tune_lightgbm(X_gbdt_tr, y_tr, X_gbdt_va, y_va, typ_va)

    print("\n=== Tuning Model 4/4: XGBoost ===")
    res_xgb = tune_xgboost(X_gbdt_tr, y_tr, X_gbdt_va, y_va, typ_va)

    tuning_all = {
        "logreg": res_lr,
        "random_forest": res_rf,
        "lightgbm": res_lgb,
        "xgboost": res_xgb,
    }

    # Save out-of-sample Validation predictions for downstream threshold & cost calibration
    df_va_meta = df_tc.loc[va_mask, ["transaction_id", "event_time", "type", "amount", "isFraud"]].reset_index(drop=True)
    df_va_meta["is_cap_10m"] = df_va_meta["amount"] == C.PAYSIM_CAP_AMOUNT
    df_va_meta["is_zero_amount"] = df_va_meta["amount"] == 0.0
    for key, r in tuning_all.items():
        df_va_meta[f"p_{key}_natural"] = r["val_prob_natural"].astype(np.float32)
        df_va_meta[f"p_{key}_balanced"] = r["val_prob_balanced"].astype(np.float32)
        df_va_meta[f"p_{key}"] = (
            r["val_prob_balanced"] if r["chosen_imbalance_mode"] == "balanced" else r["val_prob_natural"]
        ).astype(np.float32)
    val_pred_path = C.PREDICTIONS_DIR / "val_predictions.parquet"
    df_va_meta.to_parquet(val_pred_path, index=False)
    print(f"\nSaved Validation (55-70%) predictions -> {val_pred_path}")

    # Persist clean JSON of tuning trials (without large probability arrays)
    tuning_json = {}
    for key, r in tuning_all.items():
        tuning_json[key] = {
            "default_trial": r["default_trial"],
            "trials": r["trials"],
            "best_natural_params": r["best_natural_params"],
            "best_balanced_params": r["best_balanced_params"],
            "chosen_params": r["chosen_params"],
            "chosen_imbalance_mode": r["chosen_imbalance_mode"],
        }
    (C.REPORTS_DIR / "tuning_results.json").write_text(
        json.dumps(tuning_json, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 2. Final Refit on Train + Val (0-70%) and One-Time Evaluation on Test (70-100%)
    # ------------------------------------------------------------------
    print("\n=== Final Refit on Train + Val (0-70%) & Evaluation on Held-Out Test (70-100%) ===")
    df_trva = df_tc.loc[trva_mask]
    df_te = df_tc.loc[te_mask]

    # Save standalone fitted feature pipeline (for resampling experiments & deployment inspection)
    feat_pipe = build_feature_pipeline(selected_features, mode="linear", normalize_inputs=True)
    feat_pipe.fit(df_trva)
    feat_pipe_path = C.MODELS_DIR / "feature_pipeline.joblib"
    joblib.dump(feat_pipe, feat_pipe_path, compress=3)
    print(f"Saved standalone feature pipeline -> {feat_pipe_path} ({feat_pipe_path.stat().st_size / 1024:.1f} KB)")

    df_te_meta = df_te[["transaction_id", "event_time", "type", "amount", "isFraud"]].reset_index(drop=True)
    df_te_meta["is_cap_10m"] = df_te_meta["amount"] == C.PAYSIM_CAP_AMOUNT
    df_te_meta["is_zero_amount"] = df_te_meta["amount"] == 0.0
    no_artefact_mask = (~df_te_meta["is_cap_10m"] & ~df_te_meta["is_zero_amount"]).to_numpy()

    # Sample 100 real test records for API single-transaction latency benchmark
    sample_records = df_te[C.CLEAN_INPUT_COLUMNS].iloc[:100].to_dict(orient="records")

    model_comparison: dict[str, Any] = {}
    sensitivity_results: dict[str, Any] = {
        "test_artefact_counts": {
            "total_test_rows": int(len(df_te_meta)),
            "cap_10m_rows": int(df_te_meta["is_cap_10m"].sum()),
            "cap_10m_fraud": int(df_te_meta.loc[df_te_meta["is_cap_10m"], "isFraud"].sum()),
            "zero_amount_rows": int(df_te_meta["is_zero_amount"].sum()),
            "zero_amount_fraud": int(df_te_meta.loc[df_te_meta["is_zero_amount"], "isFraud"].sum()),
            "clean_no_artefact_rows": int(no_artefact_mask.sum()),
            "clean_no_artefact_fraud": int(y_te[no_artefact_mask].sum()),
        },
        "excluding_10m_cap_and_zero_amount": {},
        "context_only_without_amount": {},
    }

    for key in ("logreg", "random_forest", "lightgbm", "xgboost"):
        t0 = time.time()
        chosen_params = dict(tuning_all[key]["chosen_params"])
        # Recompute full-balanced scale_pos_weight on Train+Val if full balanced ratio was chosen
        if key in ("lightgbm", "xgboost") and chosen_params.get("scale_pos_weight", 1.0) > 100.0:
            chosen_params["scale_pos_weight"] = round(float((y_trva == 0).sum() / max((y_trva == 1).sum(), 1)), 2)

        pipe = _build_full_pipeline(key, chosen_params, selected_features, include_amount=True)
        pipe.fit(df_trva, y_trva)
        fit_sec = round(time.time() - t0, 2)

        p_te = pipe.predict_proba(df_te)[:, 1]
        df_te_meta[f"p_{key}"] = p_te.astype(np.float32)

        # Also fit & store the alternate imbalance variant's test probabilities for imbalance comparison
        alt_params = (
            dict(tuning_all[key]["best_natural_params"])
            if tuning_all[key]["chosen_imbalance_mode"] == "balanced"
            else dict(tuning_all[key]["best_balanced_params"])
        )
        if key in ("lightgbm", "xgboost") and alt_params.get("scale_pos_weight", 1.0) > 100.0:
            alt_params["scale_pos_weight"] = round(float((y_trva == 0).sum() / max((y_trva == 1).sum(), 1)), 2)
        alt_pipe = _build_full_pipeline(key, alt_params, selected_features, include_amount=True)
        alt_pipe.fit(df_trva, y_trva)
        p_te_alt = alt_pipe.predict_proba(df_te)[:, 1]
        if tuning_all[key]["chosen_imbalance_mode"] == "balanced":
            df_te_meta[f"p_{key}_balanced"] = p_te.astype(np.float32)
            df_te_meta[f"p_{key}_natural"] = p_te_alt.astype(np.float32)
        else:
            df_te_meta[f"p_{key}_natural"] = p_te.astype(np.float32)
            df_te_meta[f"p_{key}_balanced"] = p_te_alt.astype(np.float32)

        # Enable input normalization on the saved pipeline so the real-time API handles raw/clean strings
        pipe.named_steps["engineer"].normalize_inputs = True
        model_path = C.MODELS_DIR / f"{key}_pipeline.joblib"
        joblib.dump(pipe, model_path, compress=3)
        size_mb = round(model_path.stat().st_size / (1024 * 1024), 3)
        latency = _benchmark_single_tx_latency(model_path, sample_records)

        test_full = evaluate_by_type(y_te, p_te, typ_te)
        test_alt = evaluate_by_type(y_te, p_te_alt, typ_te)
        test_no_art = evaluate_by_type(y_te[no_artefact_mask], p_te[no_artefact_mask], typ_te[no_artefact_mask])

        # Grab corresponding Val metrics for side-by-side Val vs Test reporting
        chosen_val_p = (
            tuning_all[key]["val_prob_balanced"]
            if tuning_all[key]["chosen_imbalance_mode"] == "balanced"
            else tuning_all[key]["val_prob_natural"]
        )
        val_metrics = evaluate_by_type(y_va, chosen_val_p, typ_va)

        model_comparison[key] = {
            "chosen_imbalance_mode": tuning_all[key]["chosen_imbalance_mode"],
            "chosen_params": chosen_params,
            "train_val_fit_seconds": fit_sec,
            "artifact_path": str(model_path),
            "artifact_size_mb": size_mb,
            "single_tx_latency_ms": latency,
            "val_metrics": val_metrics,
            "test_metrics": test_full,
            "test_metrics_alt_imbalance": test_alt,
        }
        sensitivity_results["excluding_10m_cap_and_zero_amount"][key] = test_no_art

        tc_m = test_full["COMBINED"]
        na_m = test_no_art["COMBINED"]
        print(
            f"  [FINAL {key:14s}] fit={fit_sec:5.1f}s | size={size_mb:5.2f} MB | lat={latency['median_ms']:5.2f}ms | "
            f"Test PR-AUC={tc_m['auc_pr']:.5f} (no-10M={na_m['auc_pr']:.5f}) | "
            f"ROC={tc_m['roc_auc']:.5f} | "
            f"T_ROC={test_full['TRANSFER']['roc_auc']:.4f} CO_ROC={test_full['CASH_OUT']['roc_auc']:.4f} | "
            f"Rec@5%FPR={tc_m['recall_at_5pct_fpr']:.4f}"
        )

    test_pred_path = C.PREDICTIONS_DIR / "test_predictions.parquet"
    df_te_meta.to_parquet(test_pred_path, index=False)
    print(f"\nSaved Test (70-100%) predictions -> {test_pred_path}")

    # ------------------------------------------------------------------
    # 3. Context-Only Sensitivity Benchmark (without `amount`) vs. Theoretical Ceiling
    # ------------------------------------------------------------------
    print("\n=== Sensitivity Check: Context-Only Models (excluding amount) vs. Theoretical Ceiling ===")
    for key in ("logreg", "lightgbm", "xgboost"):
        params = dict(tuning_all[key]["best_natural_params"])
        pipe_ctx = _build_full_pipeline(key, params, selected_features, include_amount=False)
        pipe_ctx.fit(df_trva, y_trva)
        p_ctx = pipe_ctx.predict_proba(df_te)[:, 1]
        m_ctx = evaluate_by_type(y_te, p_ctx, typ_te)
        sensitivity_results["context_only_without_amount"][key] = m_ctx
        print(
            f"  [Context-only {key:10s}] "
            f"TRANSFER ROC={m_ctx['TRANSFER']['roc_auc']:.4f} PR={m_ctx['TRANSFER']['auc_pr']:.4f} Rec@5%={m_ctx['TRANSFER']['recall_at_5pct_fpr']:.4f} | "
            f"CASH_OUT ROC={m_ctx['CASH_OUT']['roc_auc']:.4f} PR={m_ctx['CASH_OUT']['auc_pr']:.4f} Rec@5%={m_ctx['CASH_OUT']['recall_at_5pct_fpr']:.4f}"
        )

    # Determine leading candidate model by Validation Combined AUC-PR (never choosing on Test!)
    recommended_model = max(
        model_comparison,
        key=lambda k: (
            model_comparison[k]["val_metrics"]["COMBINED"]["auc_pr"],
            model_comparison[k]["val_metrics"]["COMBINED"]["roc_auc"],
        ),
    )

    # Save reports and manifest
    comparison_payload = {
        "split_summary": split_summary,
        "selected_features": selected_features,
        "recommended_candidate_by_val_auc_pr": recommended_model,
        "models": model_comparison,
    }
    (C.REPORTS_DIR / "model_comparison.json").write_text(
        json.dumps(comparison_payload, indent=2), encoding="utf-8"
    )
    (C.REPORTS_DIR / "sensitivity_results.json").write_text(
        json.dumps(sensitivity_results, indent=2), encoding="utf-8"
    )

    import sklearn
    manifest = {
        "stage": "Feature Engineering & Model Development",
        "seed": C.SEED,
        "python": platform.python_version(),
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "lightgbm": lgb.__version__,
            "xgboost": xgb.__version__,
            "joblib": joblib.__version__,
        },
        "fraud_scope_types": list(C.FRAUD_TYPES),
        "split_fractions": {"train": C.TRAIN_FRAC, "val": C.VAL_FRAC, "test": C.TEST_FRAC},
        "selected_features": selected_features,
        "recommended_candidate_model": recommended_model,
        "artifacts": {
            "feature_pipeline": str(feat_pipe_path),
            "models": {
                k: {
                    "path": model_comparison[k]["artifact_path"],
                    "size_mb": model_comparison[k]["artifact_size_mb"],
                    "median_latency_ms": model_comparison[k]["single_tx_latency_ms"]["median_ms"],
                    "imbalance_mode": model_comparison[k]["chosen_imbalance_mode"],
                }
                for k in model_comparison
            },
            "predictions": {
                "val": str(val_pred_path),
                "test": str(test_pred_path),
            },
        },
    }
    (C.MODELS_DIR / "model_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"\nRecommended leading candidate (by Val AUC-PR): {recommended_model}")
    print(f"All model training, tuning, sensitivity checks, and exports completed in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
