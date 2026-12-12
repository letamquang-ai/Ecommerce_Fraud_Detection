"""Chronological Train / Validation / Test splitting with zero temporal leakage.

The cleaned dataset contains 1,805 rows where `event_time` is NaT (the raw Unix
epoch 1970-01-01 07:00:00 default). A naive `sort_values("event_time")` would
place all NaT rows at the end of the file, dumping every `event_time_missing`
row into the test set.

To keep those rows on their true chronological day WITHOUT ever exposing `step`
or calendar date to any model:
- Valid `event_time` rows use exact seconds since `WINDOW_START`.
- Missing `event_time` rows use their calendar day from `paysim_source_columns.parquet`
  (`step` column, kept aside by data cleaning specifically for checks) placed at noon
  of that day, or—if the aside file is unavailable—linear interpolation of the
  monotone original file order (PaySim rows are ordered by `step`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

WINDOW_START = pd.Timestamp(C.WINDOW_START_STR)
DAY_S = 86_400


def chronological_sort_key(
    df: pd.DataFrame,
    aside_path: Path | str | None = C.ASIDE_DATA_PATH,
) -> np.ndarray:
    """Return a float64 sort key in seconds from WINDOW_START for chronological ordering.

    This key is used ONLY to order transactions for strictly causal history
    computation and train/val/test splitting. It is NEVER used as a model feature.
    """
    et = pd.to_datetime(df["event_time"])
    ts = (et - WINDOW_START).dt.total_seconds().to_numpy(dtype=np.float64, copy=True)
    missing = np.isnan(ts)
    if not missing.any():
        return ts

    used_aside = False
    if aside_path is not None and Path(aside_path).exists() and "transaction_id" in df.columns:
        aside = pd.read_parquet(aside_path, columns=["transaction_id", "step"])
        step_map = aside.set_index("transaction_id")["step"]
        steps = df.loc[missing, "transaction_id"].map(step_map)
        if steps.notna().all():
            # Place on the true calendar day at 12:00:00 (exact hour is unknown)
            days = (steps.to_numpy(dtype=np.int64) - 1) // 24
            ts[missing] = days * DAY_S + 12 * 3600.0
            used_aside = True

    if not used_aside:
        # Fallback: original cleaned file preserves PaySim's monotone step order
        s = pd.Series(ts)
        ts = s.interpolate(method="linear").bfill().ffill().to_numpy(dtype=np.float64)

    return ts


def chronological_order(
    df: pd.DataFrame,
    aside_path: Path | str | None = C.ASIDE_DATA_PATH,
) -> np.ndarray:
    """Return integer positional indices sorting `df` chronologically with deterministic tie-breaking."""
    sort_ts = chronological_sort_key(df, aside_path=aside_path)
    tx_id = df["transaction_id"].astype(str).to_numpy()
    return np.lexsort((tx_id, sort_ts))


def assign_chronological_splits(
    df_tc: pd.DataFrame,
    sort_ts: np.ndarray,
    train_frac: float = C.TRAIN_FRAC,
    val_frac: float = C.VAL_FRAC,
) -> pd.Series:
    """Assign each row of `df_tc` (TRANSFER + CASH_OUT) to 'train', 'val', or 'test'.

    Default 55% / 15% / 30% guarantees:
    - Strictly chronological split with no temporal leakage.
    - Train + Val = first 70%, Test = last 30% (aligned with the 70/30 reference validation horizon).
    """
    n = len(df_tc)
    tx_id = df_tc["transaction_id"].astype(str).to_numpy()
    order = np.lexsort((tx_id, sort_ts))

    cut_train = int(n * train_frac)
    cut_val = int(n * (train_frac + val_frac))

    labels = np.empty(n, dtype=object)
    labels[order[:cut_train]] = "train"
    labels[order[cut_train:cut_val]] = "val"
    labels[order[cut_val:]] = "test"
    return pd.Series(labels, index=df_tc.index, name="split")


def summarize_splits(df_tc: pd.DataFrame, splits: pd.Series) -> dict:
    """Compute row counts, fraud counts, fraud rates, and time spans per split."""
    out = {}
    for name in ("train", "val", "test"):
        sub = df_tc[splits == name]
        et_valid = pd.to_datetime(sub["event_time"]).dropna()
        entry = {
            "rows": int(len(sub)),
            "share": round(len(sub) / len(df_tc), 4),
            "fraud": int(sub["isFraud"].sum()),
            "fraud_rate": round(float(sub["isFraud"].mean()), 6),
            "event_time_min": str(et_valid.min()) if len(et_valid) else None,
            "event_time_max": str(et_valid.max()) if len(et_valid) else None,
            "event_time_missing_rows": int(sub["event_time"].isna().sum()),
            "by_type": {},
        }
        for t in C.FRAUD_TYPES:
            st = sub[sub["type"] == t]
            entry["by_type"][t] = {
                "rows": int(len(st)),
                "fraud": int(st["isFraud"].sum()),
                "fraud_rate": round(float(st["isFraud"].mean()), 6),
            }
        out[name] = entry
    return out
