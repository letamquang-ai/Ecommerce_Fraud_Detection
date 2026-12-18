"""Retraining and policy rules. The limits were fixed before the backtest was run.

retrain        the model no longer catches enough fraud, or its inputs no longer look like training
review_policy  the model may be fine, but the thresholds break the limits they were chosen under
watch          a limit was crossed once; wait for the next window before acting
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Rules:
    psi_limit: float = 0.25          # usual reading of PSI: above 0.25 is a major shift
    max_shifted_inputs: int = 3      # this many shifted inputs count as drift
    recall_floor: float = 0.80       # share of the validation recall that must be kept
    min_frauds: int = 100            # fewer confirmed frauds than this: recall is not judged
    max_review_rate: float = 0.01    # limits the thresholds were selected under (eval_code.policy.Costs)
    max_block_fpr: float = 0.005
    consecutive: int = 2             # windows in a row before acting


def _streak(flag: pd.Series) -> pd.Series:
    """Length of the current run of True values."""
    flag = flag.astype(bool)
    return flag.groupby((~flag).cumsum()).cumsum().astype(int)


def apply_rules(windows: pd.DataFrame, baseline_recall: float, rules: Rules = Rules()) -> pd.DataFrame:
    """Add the breached limits and the resulting action to one row per window, oldest first.

    Expects score_psi, shifted_inputs, frauds, recall, review_rate and block_fpr.
    """
    out = windows.copy()
    out["drift_breach"] = ((out.score_psi >= rules.psi_limit)
                           | (out.shifted_inputs >= rules.max_shifted_inputs))
    out["recall_breach"] = ((out.recall < rules.recall_floor * baseline_recall)
                            & (out.frauds >= rules.min_frauds))
    out["policy_breach"] = ((out.review_rate > rules.max_review_rate)
                            | (out.block_fpr > rules.max_block_fpr))
    streaks = {name: _streak(out[f"{name}_breach"]) for name in ("drift", "recall", "policy")}
    out["action"] = "ok"
    out.loc[out[["drift_breach", "recall_breach", "policy_breach"]].any(axis=1), "action"] = "watch"
    out.loc[streaks["policy"] >= rules.consecutive, "action"] = "review_policy"
    out.loc[(streaks["drift"] >= rules.consecutive) | (streaks["recall"] >= rules.consecutive),
            "action"] = "retrain"
    return out
