"""Reuse the selected features and compare fixed-parameter imbalance variants."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from model_code import config as C
from model_code.train import _build_full_pipeline, _load_selected_features
from model_code.select import prepare_tc_dataset
from .policy import Costs, choose, curve, evaluate

OUT = Path("reports/evaluation")
CACHE = Path("data/evaluation")
METHODS = ("natural", "weighted", "under", "over", "smotenc")


def synthesize(train, target, seed=C.SEED):
    """Interpolate amount and ages within type, keeping a coherent donor context."""
    if not train.split.eq("train").all():
        raise ValueError("Resampling is restricted to train")
    positive = train[train.isFraud == 1]
    numeric = ["amount", "account_age_days", "device_known_days", "dest_prior_tx_90d"]
    rng = np.random.default_rng(seed)
    generated = []
    for kind, group in positive.groupby("type", observed=True):
        n = round((target - len(positive)) * len(group) / len(positive))
        if n <= 0:
            continue
        donors = group.dropna(subset=numeric).reset_index(drop=True)
        # Only minority neighbors enter SMOTENC. Supply a small genuine majority
        # sample to its binary API and keep ALL original negatives for training.
        majority = train.loc[(train.isFraud == 0) & (train.type == kind), numeric].dropna()
        negatives = majority.sample(len(donors)+1, random_state=seed)
        scale = StandardScaler().fit(np.log1p(donors[numeric]))
        values = pd.concat([donors[numeric], negatives])
        context = donors.groupby(["channel", "os", "browser", "device_is_shared"],
                                 dropna=False, observed=True).ngroup().to_numpy()
        x = np.column_stack([scale.transform(np.log1p(values)), np.r_[context, np.zeros(len(negatives))]])
        labels = np.arange(len(x)) < len(donors)
        sampler = SMOTENC(categorical_features=[4], sampling_strategy={1: len(donors)+n},
                          random_state=seed, k_neighbors=min(5, len(donors)-1))
        sampled, _ = sampler.fit_resample(x, labels.astype(int))
        new = sampled[len(x):]
        # Preserve joint device, geography, missingness and timing fields.
        pick = np.empty(n, dtype=int)
        for profile in np.unique(new[:, 4]):
            mask = new[:, 4] == profile
            pick[mask] = rng.choice(np.flatnonzero(context == profile), mask.sum())
        rows = donors.iloc[pick].copy()
        v = np.expm1(scale.inverse_transform(new[:, :4])).clip(min=0)
        rows["amount"] = v[:, 0].round(2)
        for i, name in enumerate(numeric[1:], 1):
            rows[name] = v[:, i].round().astype(int)
        rows["device_known_days"] = np.minimum(rows.device_known_days, rows.account_age_days)
        generated.append(rows)
    return pd.concat(generated, ignore_index=True)


def sample_indices(y, method, ratio=50, seed=C.SEED):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if method == "under":
        neg = rng.choice(neg, min(len(neg), ratio*len(pos)), replace=False)
    elif method == "over":
        pos = np.r_[pos, rng.choice(pos, max(0, len(neg)//ratio-len(pos)))]
    else:
        raise ValueError(method)
    return rng.permutation(np.r_[pos, neg])


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    features = _load_selected_features(C.REPORTS_DIR / "feature_selection_results.json")
    config = json.loads((C.REPORTS_DIR / "tuning_results.json").read_text())
    data, summary = prepare_tc_dataset()
    expected = json.loads((C.REPORTS_DIR / "split_summary.json").read_text())
    if summary != expected:
        raise ValueError(f"Split differs from the modeling report: {summary}")
    train = data.loc[data.split == "train"].reset_index(drop=True)
    val = data.loc[data.split == "val"].reset_index(drop=True)
    del data
    y = train.isFraud.to_numpy(dtype=int)
    reference = float(train.loc[y == 0, "amount"].median())
    costs = Costs(false_block=reference*.10, review=reference*.005)
    synthetic = synthesize(train, int((y == 0).sum()//50))
    results = []
    for key in ("lightgbm", "xgboost", "logreg", "random_forest"):
        # Use the smaller baseline forest for the five-way comparison on CPU.
        base = (config[key]["default_trial"]["params"] if key == "random_forest"
                else config[key]["best_natural_params"])
        pipe = _build_full_pipeline(key, base, features)
        if key == "xgboost":
            # Both boosting models use the same preprocessor.
            pipe.steps[:-1] = transform.steps
        else:
            transform = pipe[:-1]
            X = transform.fit_transform(train)
            Xv = transform.transform(val)
            extra = transform.transform(synthetic)
        for method in METHODS:
            tag = f"{key}_{method}"
            print("Training", tag, flush=True)
            params = dict(base)
            if method == "weighted":
                if key in ("lightgbm", "xgboost"):
                    params["scale_pos_weight"] = 20
                else:
                    params["class_weight"] = "balanced"
            model = _build_full_pipeline(key, params, features)[-1]
            if key != "logreg":
                model.set_params(n_jobs=8)
            if method in ("under", "over"):
                idx = sample_indices(y, method)
                xt, yt = X.iloc[idx], y[idx]
            elif method == "smotenc":
                xt = pd.concat([X, extra], ignore_index=True)
                yt = np.r_[y, np.ones(len(extra), dtype=int)]
            else:
                xt, yt = X, y
            with threadpool_limits(limits=4, user_api="blas"):
                model.fit(xt, yt)
            del xt
            pipe.steps[-1] = ("model", model)
            score = model.predict_proba(Xv)[:, 1].astype(float)
            args = val.isFraud.to_numpy(), score, val.amount.to_numpy()
            cut = choose(curve(*args), costs)
            metrics = evaluate(*args, cut, costs)
            results.append(dict(candidate=tag, rows=len(yt), fraud=int(yt.sum()), **cut, **metrics))
            print(tag, metrics["ap"], metrics["cost"], flush=True)
            joblib.dump(pipe, CACHE / f"{tag}.joblib")
            np.save(CACHE / f"{tag}.npy", score)
            pd.DataFrame(results).to_csv(CACHE / "progress.csv", index=False)
        if key != "lightgbm":
            del X, Xv, extra
    from .report import finalize
    finalize(pd.DataFrame(results), val, costs)


if __name__ == "__main__":
    run()
