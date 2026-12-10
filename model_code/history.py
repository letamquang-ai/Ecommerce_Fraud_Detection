"""Strictly causal customer and device historical features (batch + real-time online).

Design principle: zero train-serve skew and zero temporal leakage.
- Batch mode (`compute_historical_features`) computes all entity velocity, recency,
  spending-baseline, and device-sharing features across ALL 6.36M transactions in
  strictly chronological order using strictly prior rows only.
- Online mode (`OnlineFeatureStore`) maintains lightweight per-customer and per-device
  state for real-time single-transaction API scoring (Task 5), producing values
  mathematically identical to batch mode (verified by unit tests).

Special handling of cleaned data quality edge cases:
- `device_id` is None (`device_missing == True`): excluded from device grouping so
  missing fingerprints are never merged into a fake shared device.
- `event_time` is NaT (`event_time_missing == True`): excluded from sliding time
  windows and recency calculations (outputs NaN rather than fabricating timestamps).
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config as C
from .split import WINDOW_START, chronological_sort_key

HOUR_S = 3_600
DAY_S = 86_400
WEEK_S = 7 * DAY_S

# Composite key constants for O(N log N) vectorized sliding-window counts:
# valid timestamps fall in [0, ~2.76e6]. Adding KEY_SHIFT = 700_000 (> 7 days)
# guarantees (ts + KEY_SHIFT - W) >= 0 for all W <= 7 days, so binary search
# stays strictly inside the same entity's block [entity * KEY_STRIDE, (entity+1) * KEY_STRIDE).
KEY_SHIFT = 700_000
KEY_STRIDE = 10_000_000


def _window_prior_counts(
    entity_codes: np.ndarray,
    ts_sec: np.ndarray,
    windows_sec: tuple[int, ...],
) -> dict[int, np.ndarray]:
    """Exact strictly-prior transaction counts per entity for each time window (in seconds).

    Input arrays MUST already be sorted by (entity_codes, ts_sec).
    Only rows with finite timestamps should be passed here.
    """
    n = len(entity_codes)
    if n == 0:
        return {w: np.empty(0, dtype=np.float32) for w in windows_sec}

    ts_int = np.rint(ts_sec).astype(np.int64)
    keys = entity_codes.astype(np.int64) * KEY_STRIDE + (ts_int + KEY_SHIFT)
    pos = np.arange(n, dtype=np.int64)
    results: dict[int, np.ndarray] = {}
    for w in windows_sec:
        left = np.searchsorted(keys, keys - w, side="left")
        results[w] = (pos - left).astype(np.float32)
    return results


def compute_historical_features(
    df_all: pd.DataFrame,
    aside_path: Path | str | None = C.ASIDE_DATA_PATH,
) -> pd.DataFrame:
    """Compute strictly causal customer and device historical features on all transactions.

    Parameters
    ----------
    df_all : pd.DataFrame
        Cleaned transactions across ALL 5 types (`PAYMENT`, `TRANSFER`, `CASH_OUT`,
        `CASH_IN`, `DEBIT`) so customer velocity and recency reflect all wallet activity.
    aside_path : Path | str | None
        Optional path to `paysim_source_columns.parquet` used ONLY to keep the 1,805
        `event_time_missing` rows on their true day during sorting.

    Returns
    -------
    pd.DataFrame
        DataFrame aligned to `df_all.index` containing `C.HISTORY_COLUMNS`.
    """
    n = len(df_all)
    if n == 0:
        return pd.DataFrame(columns=C.HISTORY_COLUMNS, index=df_all.index, dtype=np.float32)

    sort_ts = chronological_sort_key(df_all, aside_path=aside_path)
    et = pd.to_datetime(df_all["event_time"])
    exact_ts = (et - WINDOW_START).dt.total_seconds().to_numpy(dtype=np.float64)
    valid_et = ~np.isnan(exact_ts)
    tx_id = df_all["transaction_id"].astype(str).to_numpy()
    amount = df_all["amount"].to_numpy(dtype=np.float64)
    is_tc = df_all["type"].astype(str).isin(C.FRAUD_TYPES).to_numpy(dtype=np.float64)

    # ------------------------------------------------------------------
    # 1. Per-customer causal aggregates
    # ------------------------------------------------------------------
    cust_codes, _ = pd.factorize(df_all["customer_id"], sort=False)
    cust_codes = cust_codes.astype(np.int64)

    # Sort stably by (customer_id, chronological_sort_ts, transaction_id)
    c_order = np.lexsort((tx_id, sort_ts, cust_codes))
    cc = cust_codes[c_order]
    c_amt = amount[c_order]
    c_tc = is_tc[c_order]
    c_exact = exact_ts[c_order]
    c_valid = valid_et[c_order]

    # Group boundaries for contiguous customer slices
    is_new_cust = np.empty(n, dtype=bool)
    is_new_cust[0] = True
    is_new_cust[1:] = cc[1:] != cc[:-1]
    pos = np.arange(n, dtype=np.int64)
    grp_start = np.maximum.accumulate(np.where(is_new_cust, pos, 0))

    prior_cnt = (pos - grp_start).astype(np.float32)

    # Cumulative prior amount sum and prior TRANSFER/CASH_OUT count
    amt_csum = np.cumsum(c_amt)
    grp_amt_base = amt_csum[grp_start] - c_amt[grp_start]
    prior_amt_sum = (amt_csum - c_amt) - grp_amt_base

    tc_csum = np.cumsum(c_tc)
    grp_tc_base = tc_csum[grp_start] - c_tc[grp_start]
    prior_tc_sum = (tc_csum - c_tc) - grp_tc_base

    with np.errstate(divide="ignore", invalid="ignore"):
        prior_mean_amt = np.where(prior_cnt > 0, prior_amt_sum / prior_cnt, np.nan)
        amt_log_ratio = np.where(
            prior_cnt > 0,
            np.log1p(np.maximum(c_amt, 0.0)) - np.log1p(np.maximum(prior_mean_amt, 0.0)),
            np.nan,
        ).astype(np.float32)
        prior_tc_share = np.where(prior_cnt > 0, prior_tc_sum / prior_cnt, np.nan).astype(np.float32)

    # Time since last valid-timestamp transaction by the same customer
    # Carry forward the most recent valid timestamp inside each customer block
    secs_since_last = np.full(n, np.nan, dtype=np.float32)
    valid_idx = np.flatnonzero(c_valid)
    if len(valid_idx) > 0:
        v_cc = cc[valid_idx]
        v_ts = c_exact[valid_idx]
        same_prev = np.empty(len(valid_idx), dtype=bool)
        same_prev[0] = False
        same_prev[1:] = v_cc[1:] == v_cc[:-1]
        diffs = np.full(len(valid_idx), np.nan, dtype=np.float64)
        diffs[same_prev] = v_ts[same_prev] - v_ts[:-1][same_prev[1:]]
        secs_since_last[valid_idx] = diffs.astype(np.float32)

        # Sliding-window velocity counts (1h, 24h, 7d) on valid timestamps
        win_counts = _window_prior_counts(v_cc, v_ts, (HOUR_S, DAY_S, WEEK_S))
        tx_1h = np.full(n, np.nan, dtype=np.float32)
        tx_24h = np.full(n, np.nan, dtype=np.float32)
        tx_7d = np.full(n, np.nan, dtype=np.float32)
        tx_1h[valid_idx] = win_counts[HOUR_S]
        tx_24h[valid_idx] = win_counts[DAY_S]
        tx_7d[valid_idx] = win_counts[WEEK_S]
    else:
        tx_1h = np.full(n, np.nan, dtype=np.float32)
        tx_24h = np.full(n, np.nan, dtype=np.float32)
        tx_7d = np.full(n, np.nan, dtype=np.float32)

    # Distinct non-null devices used by this customer up to and including this row
    dev_series = df_all["device_id"].iloc[c_order]
    dev_notna = dev_series.notna().to_numpy()
    dev_codes_all, _ = pd.factorize(dev_series, sort=False)  # -1 for NaN
    # Mark first occurrence of each (customer_id, non-null device_id) in chronological order
    first_cust_dev = np.zeros(n, dtype=np.int32)
    if dev_notna.any():
        pair_df = pd.DataFrame({"c": cc[dev_notna], "d": dev_codes_all[dev_notna]})
        is_first_pair = ~pair_df.duplicated().to_numpy()
        first_cust_dev[dev_notna] = is_first_pair.astype(np.int32)
    dev_csum = np.cumsum(first_cust_dev, dtype=np.int64)
    grp_dev_base = dev_csum[grp_start] - first_cust_dev[grp_start]
    cust_distinct_devs = (dev_csum - grp_dev_base).astype(np.float32)

    # Scatter customer features back to original positional order
    out_data: dict[str, np.ndarray] = {}
    for col_name, arr in (
        ("cust_prior_tx_count", prior_cnt),
        ("cust_tx_count_1h", tx_1h),
        ("cust_tx_count_24h", tx_24h),
        ("cust_tx_count_7d", tx_7d),
        ("cust_secs_since_last_tx", secs_since_last),
        ("cust_amount_log_ratio", amt_log_ratio),
        ("cust_prior_tc_share", prior_tc_share),
        ("cust_distinct_devices_so_far", cust_distinct_devs),
    ):
        target = np.empty(n, dtype=np.float32)
        target[c_order] = arr
        out_data[col_name] = target

    # ------------------------------------------------------------------
    # 2. Per-device causal aggregates (strictly excluding missing device_id!)
    # ------------------------------------------------------------------
    dev_cust_so_far = np.full(n, np.nan, dtype=np.float32)
    dev_is_shared = np.full(n, np.nan, dtype=np.float32)
    dev_prior_24h = np.full(n, np.nan, dtype=np.float32)
    dev_prior_cnt = np.full(n, np.nan, dtype=np.float32)

    has_dev = df_all["device_id"].notna().to_numpy()
    if has_dev.any():
        dev_pos = np.flatnonzero(has_dev)
        d_codes, _ = pd.factorize(df_all["device_id"].iloc[dev_pos], sort=False)
        d_codes = d_codes.astype(np.int64)
        d_cust = cust_codes[dev_pos]
        d_sort_ts = sort_ts[dev_pos]
        d_exact_ts = exact_ts[dev_pos]
        d_valid_et = valid_et[dev_pos]
        d_tx_id = tx_id[dev_pos]

        d_order = np.lexsort((d_tx_id, d_sort_ts, d_codes))
        dc = d_codes[d_order]
        dcust = d_cust[d_order]
        d_ex = d_exact_ts[d_order]
        d_val = d_valid_et[d_order]
        m = len(dev_pos)

        is_new_dev = np.empty(m, dtype=bool)
        is_new_dev[0] = True
        is_new_dev[1:] = dc[1:] != dc[:-1]
        dpos = np.arange(m, dtype=np.int64)
        d_grp_start = np.maximum.accumulate(np.where(is_new_dev, dpos, 0))

        # Strictly prior transactions on this device
        dp_cnt = (dpos - d_grp_start).astype(np.float32)

        # Distinct customers seen on this device up to and including this row
        pair_dc = pd.DataFrame({"d": dc, "c": dcust})
        is_first_dc = (~pair_dc.duplicated().to_numpy()).astype(np.int32)
        dc_csum = np.cumsum(is_first_dc, dtype=np.int64)
        d_base = dc_csum[d_grp_start] - is_first_dc[d_grp_start]
        d_uniq_cust = (dc_csum - d_base).astype(np.float32)
        d_shared = (d_uniq_cust >= 2.0).astype(np.float32)

        # Prior device transactions in the last 24h (valid timestamps only)
        d_24h = np.full(m, np.nan, dtype=np.float32)
        dv_idx = np.flatnonzero(d_val)
        if len(dv_idx) > 0:
            d_win = _window_prior_counts(dc[dv_idx], d_ex[dv_idx], (DAY_S,))
            d_24h[dv_idx] = d_win[DAY_S]

        orig_idx = dev_pos[d_order]
        dev_cust_so_far[orig_idx] = d_uniq_cust
        dev_is_shared[orig_idx] = d_shared
        dev_prior_24h[orig_idx] = d_24h
        dev_prior_cnt[orig_idx] = dp_cnt

    out_data["device_customers_so_far"] = dev_cust_so_far
    out_data["device_is_shared"] = dev_is_shared
    out_data["device_prior_tx_24h"] = dev_prior_24h
    out_data["device_prior_tx_count"] = dev_prior_cnt

    return pd.DataFrame(out_data, index=df_all.index)[C.HISTORY_COLUMNS]


# ---------------------------------------------------------------------------
# Online / Single-Transaction Feature Store (for Task 5 Real-Time API)
# ---------------------------------------------------------------------------
@dataclass
class _CustomerState:
    tx_count: int = 0
    amount_sum: float = 0.0
    tc_count: int = 0
    valid_timestamps: list[float] = field(default_factory=list)
    devices: set[str] = field(default_factory=set)


@dataclass
class _DeviceState:
    tx_count: int = 0
    customers: set[str] = field(default_factory=set)
    valid_timestamps: list[float] = field(default_factory=list)


class OnlineFeatureStore:
    """In-memory streaming entity feature store matching `compute_historical_features`.

    Used by the real-time scoring API (Task 5) to compute identical customer and
    device historical features for a single incoming transaction, and optionally
    update entity state once the event is accepted.
    """

    def __init__(self) -> None:
        self._customers: dict[str, _CustomerState] = defaultdict(_CustomerState)
        self._devices: dict[str, _DeviceState] = defaultdict(_DeviceState)

    @staticmethod
    def _parse_ts(event_time: Any) -> float | None:
        if event_time is None or (isinstance(event_time, float) and np.isnan(event_time)):
            return None
        ts = pd.to_datetime(event_time, errors="coerce")
        if pd.isna(ts):
            return None
        if getattr(ts, "tzinfo", None) is not None:
            ts = ts.tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=7)
        if ts.year < 2000:
            return None
        return float((ts - WINDOW_START).total_seconds())

    def compute_for_record(self, record: dict[str, Any], update: bool = True) -> dict[str, float]:
        """Compute historical features for one transaction dict and optionally update state."""
        cust_id = record.get("customer_id")
        dev_id = record.get("device_id")
        if dev_id is not None and (pd.isna(dev_id) or str(dev_id).strip() == ""):
            dev_id = None
        else:
            dev_id = str(dev_id) if dev_id is not None else None

        tx_type = str(record.get("type", ""))
        amount = float(record.get("amount", 0.0))
        ts = self._parse_ts(record.get("event_time"))

        # --- Customer features ---
        cstate = self._customers[str(cust_id)] if cust_id is not None else _CustomerState()
        prior_cnt = float(cstate.tx_count)
        if cstate.tx_count > 0:
            prior_mean_amt = cstate.amount_sum / cstate.tx_count
            amt_log_ratio = float(np.log1p(max(amount, 0.0)) - np.log1p(max(prior_mean_amt, 0.0)))
            prior_tc_share = float(cstate.tc_count / cstate.tx_count)
        else:
            amt_log_ratio = float("nan")
            prior_tc_share = float("nan")

        if ts is not None:
            vts = cstate.valid_timestamps
            secs_since_last = float(ts - vts[-1]) if vts else float("nan")
            n_vts = len(vts)
            tx_1h = float(n_vts - bisect_left(vts, ts - HOUR_S))
            tx_24h = float(n_vts - bisect_left(vts, ts - DAY_S))
            tx_7d = float(n_vts - bisect_left(vts, ts - WEEK_S))
        else:
            secs_since_last = float("nan")
            tx_1h = float("nan")
            tx_24h = float("nan")
            tx_7d = float("nan")

        # Distinct devices including current transaction's non-null device
        extra_dev = 1 if (dev_id is not None and dev_id not in cstate.devices) else 0
        cust_distinct_devs = float(len(cstate.devices) + extra_dev)

        # --- Device features ---
        if dev_id is not None:
            dstate = self._devices[dev_id]
            dev_prior_cnt = float(dstate.tx_count)
            extra_cust = 1 if (cust_id is not None and str(cust_id) not in dstate.customers) else 0
            dev_cust_so_far = float(len(dstate.customers) + extra_cust)
            dev_is_shared = 1.0 if dev_cust_so_far >= 2.0 else 0.0
            if ts is not None:
                dvts = dstate.valid_timestamps
                dev_prior_24h = float(len(dvts) - bisect_left(dvts, ts - DAY_S))
            else:
                dev_prior_24h = float("nan")
        else:
            dev_prior_cnt = float("nan")
            dev_cust_so_far = float("nan")
            dev_is_shared = float("nan")
            dev_prior_24h = float("nan")

        if update:
            if cust_id is not None:
                cstate.tx_count += 1
                cstate.amount_sum += amount
                if tx_type in C.FRAUD_TYPES:
                    cstate.tc_count += 1
                if ts is not None:
                    cstate.valid_timestamps.append(ts)
                if dev_id is not None:
                    cstate.devices.add(dev_id)
            if dev_id is not None:
                dstate = self._devices[dev_id]
                dstate.tx_count += 1
                if cust_id is not None:
                    dstate.customers.add(str(cust_id))
                if ts is not None:
                    dstate.valid_timestamps.append(ts)

        return {
            "cust_prior_tx_count": prior_cnt,
            "cust_tx_count_1h": tx_1h,
            "cust_tx_count_24h": tx_24h,
            "cust_tx_count_7d": tx_7d,
            "cust_secs_since_last_tx": secs_since_last,
            "cust_amount_log_ratio": amt_log_ratio,
            "cust_prior_tc_share": prior_tc_share,
            "cust_distinct_devices_so_far": cust_distinct_devs,
            "device_customers_so_far": dev_cust_so_far,
            "device_is_shared": dev_is_shared,
            "device_prior_tx_24h": dev_prior_24h,
            "device_prior_tx_count": dev_prior_cnt,
        }
