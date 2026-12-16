"""Replay the held-out period day by day as if the model were live, and apply the triggers.

    python -m monitor_code.run

Uses the deployed bundle, so run `python -m deploy_code.build_bundle` first.
Needs data/features/tc_with_history.parquet (see the README).
Outputs go to reports/monitoring/, plus two samples in data/monitoring/ for the Evidently report.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import joblib
import pandas as pd

from deploy_code import config as D
from model_code import config as C

from . import figures
from .data import load_scored
from .drift import psi
from .triggers import Rules, apply_rules

OUT = Path("reports/monitoring")
SAMPLES = Path("data/monitoring")
PERFORMANCE_DAYS = 3     # about 750 frauds per window, enough for a stable recall
MIN_DRIFT_ROWS = 1_000   # smaller days are skipped: their PSI is mostly sampling noise
EVIDENTLY_ROWS = 20_000
EVIDENTLY_DAYS = 7


def performance(rows: pd.DataFrame, cuts: dict) -> dict:
    """Alert quality before review. NaN where a ratio has no denominator."""
    fraud = rows.isFraud.to_numpy() == 1
    alert = rows.score.to_numpy() >= cuts["review"]
    block = rows.score.to_numpy() >= cuts["block"]
    amount = rows.amount.to_numpy()
    ratio = lambda a, b: float(a / b) if b else float("nan")  # noqa: E731
    return {"transactions": len(rows), "frauds": int(fraud.sum()),
            "precision": ratio((alert & fraud).sum(), alert.sum()),
            "recall": ratio((alert & fraud).sum(), fraud.sum()),
            "amount_recall": ratio(amount[alert & fraud].sum(), amount[fraud].sum()),
            "review_rate": ratio((alert & ~block).sum(), len(rows)),
            "block_fpr": ratio((block & ~fraud).sum(), (~fraud).sum())}


def rolling_performance(outcome: pd.DataFrame, cuts: dict, days: pd.DatetimeIndex) -> pd.DataFrame:
    day = outcome.event_time.dt.normalize()
    rows = []
    for end in days:
        window = outcome[(day <= end) & (day > end - pd.Timedelta(days=PERFORMANCE_DAYS))]
        for scope in ("all", *C.FRAUD_TYPES):
            part = window if scope == "all" else window[window.type == scope]
            rows.append({"day": end.date(), "scope": scope, **performance(part, cuts)})
    return pd.DataFrame(rows)


def daily_drift(signals: pd.DataFrame, day: pd.Series, reference: dict) -> pd.DataFrame:
    """One row per day and signal, for days with enough transactions."""
    parts = []
    for date, index in signals.groupby(day).groups.items():
        if len(index) >= MIN_DRIFT_ROWS:
            values = psi(reference, signals.loc[index])
            parts.append(pd.DataFrame({"day": date.date(), "signal": values.index, "psi": values.to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def summarise(drift: pd.DataFrame, rolling: pd.DataFrame, baseline_recall: float, rules: Rules) -> pd.DataFrame:
    wide = drift.pivot(index="day", columns="signal", values="psi")
    inputs = wide.drop(columns="risk_score")
    days = rolling[rolling.scope == "all"].drop(columns="scope").set_index("day")
    days["score_psi"] = wide["risk_score"]
    days["shifted_inputs"] = (inputs >= rules.psi_limit).sum(axis=1).reindex(days.index)
    days["shifted_names"] = inputs.apply(
        lambda r: ", ".join(r.index[r >= rules.psi_limit]), axis=1).reindex(days.index).fillna("")
    return apply_rules(days.reset_index(), baseline_recall, rules)


def replay(outcome: pd.DataFrame, signals: pd.DataFrame, reference: dict, cuts: dict,
           baseline_recall: float, rules: Rules) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (daily drift, rolling performance, daily status)."""
    day = outcome.event_time.dt.normalize()
    drift = daily_drift(signals, day, reference)
    rolling = rolling_performance(outcome, cuts, pd.DatetimeIndex(sorted(day.dropna().unique())))
    return drift, rolling, summarise(drift, rolling, baseline_recall, rules)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    pipeline = joblib.load(D.PIPELINE_PATH)
    policy = json.loads(D.POLICY_PATH.read_text(encoding="utf-8"))
    reference = json.loads(D.REFERENCE_PATH.read_text(encoding="utf-8"))
    cuts, rules = policy["thresholds"], Rules()

    _, train = load_scored("train", pipeline)
    validation = performance(load_scored("val", pipeline)[0], cuts)

    outcome, signals = load_scored("test", pipeline)
    drift, rolling, status = replay(outcome, signals, reference, cuts, validation["recall"], rules)
    day = outcome.event_time.dt.normalize()

    drift.round(5).to_csv(OUT / "daily_drift.csv", index=False)
    rolling.round(6).to_csv(OUT / "rolling_performance.csv", index=False)
    status.round(6).to_csv(OUT / "daily_status.csv", index=False)
    summary = {"model": policy["candidate"], "thresholds": cuts, "rules": asdict(rules),
               "performance_window_days": PERFORMANCE_DAYS, "validation": validation,
               "replay": performance(outcome, cuts),
               "undated_transactions": int(day.isna().sum()),
               "first_action": {a: str(status.loc[status.action == a, "day"].min())
                                for a in status.action.unique()},
               "latest": {"day": str(status.day.iloc[-1]), "action": status.action.iloc[-1]}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    figures.performance(rolling, validation["recall"], rules, OUT / "rolling_performance.png")
    figures.drift(drift, rules, OUT / "daily_drift.png")

    last = signals[day > day.max() - pd.Timedelta(days=EVIDENTLY_DAYS)]
    for name, frame in (("reference", train), ("current", last)):
        sample = frame.sample(min(EVIDENTLY_ROWS, len(frame)), random_state=C.SEED)
        sample.to_parquet(SAMPLES / f"{name}.parquet", index=False)
    print(status.to_string(), json.dumps(summary, indent=2), sep="\n")


if __name__ == "__main__":
    main()
