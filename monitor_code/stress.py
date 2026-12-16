"""Do the triggers react to real problems? Break the replayed payments on purpose and count.

    python -m monitor_code.stress      writes reports/monitoring/stress_test.csv

Every scenario starts on the same day, so the delay until the first action can be read off.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from deploy_code import config as D

from .data import load_scored
from .run import OUT, performance, replay
from .triggers import Rules

START = pd.Timestamp("2026-09-22")


def amounts_times_five(data: pd.DataFrame, after: np.ndarray) -> None:
    data.loc[after, "amount"] *= 5


def device_feed_lost(data: pd.DataFrame, after: np.ndarray) -> None:
    for column in ("device_known_days", "device_customers_so_far", "device_is_shared"):
        data[column] = data[column].astype("float64").mask(after)
    data.loc[after, "device_missing"] = True


def fraud_in_small_amounts(data: pd.DataFrame, after: np.ndarray) -> None:
    """Fraudsters split what they steal. Legitimate payments do not change."""
    data.loc[after & data.isFraud.eq(1).to_numpy(), "amount"] /= 20


SCENARIOS = {"none": None, "amounts_times_five": amounts_times_five,
             "device_feed_lost": device_feed_lost, "fraud_in_small_amounts": fraud_in_small_amounts}


def main() -> None:
    pipeline = joblib.load(D.PIPELINE_PATH)
    cuts = json.loads(D.POLICY_PATH.read_text(encoding="utf-8"))["thresholds"]
    reference = json.loads(D.REFERENCE_PATH.read_text(encoding="utf-8"))
    baseline = performance(load_scored("val", pipeline)[0], cuts)["recall"]
    rows = []
    for name, breakage in SCENARIOS.items():
        def change(data, breakage=breakage):
            if breakage is not None:
                breakage(data, (data.event_time >= START).to_numpy())
            return data

        _, _, status = replay(*load_scored("test", pipeline, change), reference, cuts, baseline, Rules())
        hit = status[pd.to_datetime(status.day) >= START]
        acted = hit[hit.action.isin(["retrain", "review_policy"])]
        first = acted.iloc[0] if len(acted) else None
        rows.append({
            "scenario": name,
            "first_action": first.action if first is not None else "none",
            "days_to_action": (pd.Timestamp(first.day) - START).days + 1 if first is not None else None,
            "drift_days": int(hit.drift_breach.sum()), "recall_days": int(hit.recall_breach.sum()),
            "policy_days": int(hit.policy_breach.sum()), "days": len(hit),
            "max_score_psi": round(hit.score_psi.max(), 3), "min_recall": round(hit.recall.min(), 3),
            "shifted_signals": ", ".join(sorted({s for v in hit.shifted_names for s in v.split(", ") if s})),
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "stress_test.csv", index=False)
    print(table.to_string())


if __name__ == "__main__":
    main()
