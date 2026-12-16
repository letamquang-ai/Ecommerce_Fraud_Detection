"""Population stability index (PSI) of the model's inputs and score against the training data.

PSI = sum((current share - reference share) * ln(current share / reference share)) over bins.
Bins are fixed on the reference, so every later window is measured with the same ruler.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# What the model reads, one entry per underlying signal. Interactions and flags derived
# from these would only count the same shift twice.
NUMERIC = ["log_amount", "log_account_age", "log_device_known_days", "log_dest_prior_tx_90d",
           "log_ip_distance", "failed_attempts_24h", "event_hour", "province_mismatch",
           "ip_foreign", "device_customers_so_far", "risk_score"]
CATEGORICAL = ["type", "channel", "os", "browser"]
FEATURES = NUMERIC + CATEGORICAL

FLOOR = 1e-4  # share given to an empty bin, so one unseen value cannot make PSI infinite


def _shares(values: pd.Series, spec: dict) -> np.ndarray:
    """Share of rows per bin. The last bin is 'missing' or, for categories, 'anything else'."""
    if spec["kind"] == "numeric":
        x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        ok = ~np.isnan(x)
        bins = np.searchsorted(spec["edges"], x[ok], side="right")
        counts = np.bincount(bins, minlength=len(spec["edges"]) + 1)
        counts = np.r_[counts, (~ok).sum()]
    else:
        found = values.astype("string").value_counts()
        counts = found.reindex(spec["levels"]).fillna(0).to_numpy(dtype=float)
        counts = np.r_[counts, len(values) - counts.sum()]
    return counts / max(len(values), 1)


def fit_reference(frame: pd.DataFrame, bins: int = 10) -> dict:
    """Freeze bin edges and shares on the training data. The result is plain JSON."""
    reference = {}
    for name in FEATURES:
        if name in NUMERIC:
            x = frame[name].dropna().to_numpy(dtype=float)
            levels = np.unique(x)
            # Few distinct values: one bin each. Otherwise deciles, where repeated edges collapse.
            edges = levels[1:] if len(levels) <= bins else np.unique(
                np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1]))
            spec = {"kind": "numeric", "edges": [float(e) for e in edges]}
        else:
            spec = {"kind": "categorical", "levels": sorted(frame[name].astype(str).unique())}
        spec["shares"] = [float(s) for s in _shares(frame[name], spec)]
        reference[name] = spec
    return {"rows": int(len(frame)), "features": reference}


def psi(reference: dict, frame: pd.DataFrame) -> pd.Series:
    """PSI per monitored feature for one window of scored transactions."""
    out = {}
    for name, spec in reference["features"].items():
        expected = np.maximum(spec["shares"], FLOOR)
        actual = np.maximum(_shares(frame[name], spec), FLOOR)
        out[name] = float(np.sum((actual - expected) * np.log(actual / expected)))
    return pd.Series(out, name="psi")
