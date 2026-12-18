"""Score one chronological split with the final model."""
from __future__ import annotations

import pandas as pd

from model_code.select import FEATURE_CACHE_PATH

from .drift import FEATURES


def load_scored(split: str, pipeline, change=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (outcomes, monitored signals) of one split. `change` edits the payments before scoring."""
    data = pd.read_parquet(FEATURE_CACHE_PATH, filters=[("split", "=", split)]).reset_index(drop=True)
    if change is not None:
        data = change(data)
    engineered = pipeline.named_steps["engineer"].transform(data)
    score = pipeline[1:].predict_proba(engineered)[:, 1].astype(float)
    outcome = data[["event_time", "type", "amount", "isFraud"]].assign(score=score)
    signals = engineered.reindex(columns=[f for f in FEATURES if f != "risk_score"]).assign(risk_score=score)
    return outcome, signals[FEATURES]
