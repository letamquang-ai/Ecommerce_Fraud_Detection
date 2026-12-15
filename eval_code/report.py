"""Freeze the validation choice before scoring the latest time window."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from model_code.select import FEATURE_CACHE_PATH
from .policy import capacity_table, choose, curve, evaluate

OUT = Path("reports/evaluation")
CACHE = Path("data/evaluation")


def family_winners(ranked):
    """Input is sorted by validation cost, then descending AP."""
    families = ranked.candidate.str.rsplit("_", n=1).str[0]
    return ranked.candidate[~families.duplicated()].tolist()


def compare(names, y):
    """Draw one cost-selected variant per family to keep each panel readable."""
    fig, (pr, roc) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for name in names:
        scores = np.load(CACHE / f"{name}.npy")
        precision, recall, _ = precision_recall_curve(y, scores, drop_intermediate=True)
        fpr, tpr, _ = roc_curve(y, scores)
        pr.step(recall, precision, where="post", label=name)
        roc.plot(fpr, tpr, label=name)
    pr.axhline(y.mean(), color="grey", ls="--")
    pr.set(title="Precision–recall", xlabel="Recall", ylabel="Precision")
    roc.plot([0, 1], [0, 1], "--", color="grey")
    roc.set(title="ROC", xlabel="False positive rate", ylabel="True positive rate")
    for ax in (pr, roc):
        ax.legend(fontsize=8)
    fig.suptitle("Validation • lowest-cost variant per classifier", weight="bold")
    fig.savefig(OUT / "comparison.png", dpi=150)
    plt.close(fig)


def plot_test_by_type(test, scores):
    """Compare frozen validation selections on the same two test subsets."""
    for kind, title, xlabel, ylabel in [
        ("pr", "Precision–recall", "Recall", "Precision"),
        ("roc", "ROC", "False positive rate", "True positive rate"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        for ax, tx_type in zip(axes, ("TRANSFER", "CASH_OUT")):
            mask = test.type.eq(tx_type).to_numpy()
            y = test.isFraud.to_numpy()[mask]
            for name, values in scores.items():
                pred = values[mask]
                if kind == "pr":
                    precision, recall, _ = precision_recall_curve(y, pred, drop_intermediate=True)
                    ax.step(recall, precision, where="post",
                            label=f"{name}   AP {average_precision_score(y, pred):.4f}")
                else:
                    fpr, tpr, _ = roc_curve(y, pred)
                    ax.plot(fpr, tpr, label=f"{name}   AUC {roc_auc_score(y, pred):.4f}")
            if kind == "pr":
                ax.axhline(y.mean(), color="grey", ls="--", label=f"Fraud rate {y.mean():.3%}")
            else:
                ax.plot([0, 1], [0, 1], "--", color="grey", label="Random   AUC 0.5000")
            ax.set(title=f"{tx_type}  ·  {y.sum():,} frauds in {len(y):,} payments",
                   xlabel=xlabel, ylabel=ylabel, xlim=(-.01, 1.01), ylim=(-.015, 1.02))
            ax.grid(alpha=.2)
            ax.legend(loc="upper right" if kind == "pr" else "lower right", fontsize=9)
        fig.suptitle(f"{title} by transaction type  ·  Held-out test", weight="bold", fontsize=15)
        fig.savefig(OUT / f"test_{kind}_by_type.png", dpi=150)
        plt.close(fig)


def plot(table, costs, cuts, y, score):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    ax, gain, cal, risk = axes.ravel()
    ax.step(table.recall.iloc[1:], table.precision.iloc[1:], where="pre")
    ax.axhline(y.mean(), color="grey", ls="--")
    ax.set(title="Precision–recall", xlabel="Recall", ylabel="Precision")
    gain.plot(table.k/len(y), table.recall)
    gain.plot([0, 1], [0, 1], "--", color="grey")
    gain.set(title="Cumulative gain", xlabel="Share flagged", ylabel="Fraud captured")
    observed, predicted = calibration_curve(y, score, n_bins=15, strategy="quantile")
    cal.plot(predicted, observed, "o-")
    end = max(predicted.max(), observed.max())
    cal.plot([0, end], [0, end], "--", color="grey")
    cal.set(title="Calibration by score quantile", xlabel="Mean score", ylabel="Observed fraud rate")
    # Slice through the optimum: keep block fixed and vary the review cutoff.
    b = table.loc[table.threshold == cuts["block"]].iloc[0]
    points = table[table.k >= b.k]
    cost = ((table.caught.iloc[-1]-b.caught)*costs.loss_rate + b.fp*costs.false_block
            + (points.k-b.k)*costs.review
            - (points.caught-b.caught)*costs.loss_rate*costs.detection)
    risk.plot(points.threshold, cost/1e6)
    feasible = points.k-b.k <= costs.capacity*len(y)
    limit = points.threshold[feasible].min()
    risk.axvspan(0, limit, color="grey", alpha=.16, label="Above review capacity")
    risk.axvline(cuts["review"], color="darkorange", ls="--", label="Selected review cutoff")
    risk.set(title="Cost at fixed block cutoff", xlabel="Review cutoff",
             ylabel="Expected cost (million source units)")
    risk.set_xlim(0, min(1., cuts["block"]))
    risk.legend()
    fig.suptitle("Validation • selected policy", weight="bold")
    fig.savefig(OUT / "validation.png", dpi=150)
    plt.close(fig)


def finalize(results, val, costs):
    ranked = results.sort_values(["cost", "ap"], ascending=[True, False])
    ranked.to_csv(OUT / "validation.csv", index=False)
    best = ranked.iloc[0]
    cuts = {k: float(best[k]) for k in ("review", "block")}
    name = best.candidate
    target = Path("models/evaluation")
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CACHE / f"{name}.joblib", target / "pipeline.joblib")
    policy = dict(candidate=name, thresholds=cuts, assumptions=asdict(costs),
                  scope=["TRANSFER", "CASH_OUT"], trained_on="train", selected_on="val")
    (target / "policy.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
    shutil.copyfile(target / "policy.json", OUT / "policy.json")
    score = np.load(CACHE / f"{name}.npy")
    y, amount = val.isFraud.to_numpy(), val.amount.to_numpy()
    selected = family_winners(ranked)
    compare(selected, y)
    table = curve(y, score, amount)
    plot(table, costs, cuts, y, score)
    max_f1 = float(table.loc[table.f1.idxmax(), "threshold"])
    options = {
        "default": dict(review=.5, block=.5),
        "max_f1": dict(review=max_f1, block=max_f1),
        "block_only_constrained": choose(table, replace(costs, capacity=0)),
        "three_bands": cuts,
    }
    benchmarks = [dict(rule=rule, **t, **evaluate(y, score, amount, t, costs))
                  for rule, t in options.items()]
    pd.DataFrame(benchmarks).to_csv(OUT / "thresholds.csv", index=False)
    scenarios = []
    for multiplier in (.6, .8, 1., 1.2, 1.4):
        adjusted = replace(costs, loss_rate=costs.loss_rate*multiplier)
        t = choose(table, adjusted)
        scenarios.append(dict(multiplier=multiplier, **t, **evaluate(y, score, amount, t, adjusted),
                              frozen_cost=evaluate(y, score, amount, cuts, adjusted)["cost"]))
    pd.DataFrame(scenarios).to_csv(OUT / "sensitivity.csv", index=False)
    capacity = [capacity_table(table).assign(split="validation")]
    del table
    test = pd.read_parquet(FEATURE_CACHE_PATH, filters=[("split", "=", "test")])
    rows = []
    ranked_by_name = ranked.set_index("candidate")
    test_scores = {}
    previous = None
    for key in results.candidate:
        pipe = joblib.load(CACHE / f"{key}.joblib")
        family = key.rsplit("_", 1)[0]
        if family != previous:
            matrix = pipe[:-1].transform(test)
            previous = family
        pred = pipe[-1].predict_proba(matrix)[:, 1].astype(float)
        if key in selected:
            test_scores[key] = pred
        fixed = ranked_by_name.loc[key, ["review", "block"]].to_dict()
        masks = {"all": np.ones(len(test), dtype=bool)}
        if key == name:
            np.testing.assert_allclose(pipe.predict_proba(test.head(256))[:, 1], pred[:256])
            masks.update({t: test.type.eq(t).to_numpy() for t in policy["scope"]})
            masks["without_cap_zero"] = ~test.amount.isin([0, 10_000_000]).to_numpy()
            capacity.append(capacity_table(curve(test.isFraud, pred, test.amount)).assign(split="test"))
        for scope, mask in masks.items():
            metrics = evaluate(test.isFraud[mask], pred[mask], test.amount[mask], fixed, costs)
            rows.append(dict(candidate=key, scope=scope, **fixed, **metrics))
    plot_test_by_type(test, {key: test_scores[key] for key in selected})
    pd.concat(capacity).to_csv(OUT / "capacity.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "test.csv", index=False)
    print(policy, next(row for row in rows if row["candidate"] == name), flush=True)
