"""Turn the clean merged table into the raw file by planting realistic
data-quality problems, and log every change.

Each problem copies a way real payment logs go wrong (a fingerprint script
blocked by the browser, a counter service that was down for a few hours, a
profile still carrying a province name from before the 2025 merger, a retry
that wrote the same event twice). Rows are picked without looking at the
label. PaySim's own columns are never touched.
"""

from __future__ import annotations

import unicodedata

import numpy as np
import pandas as pd

from . import config as C
from .config import RAW_COLUMNS

# Data-quality issues planted in the raw file (all chosen without looking at
# the label). Rates are shares of rows unless stated otherwise.
QUALITY = {
    "duplicate_rows": 0.0015,              # logged twice by an ingestion retry
    "event_time_utc_iso": 0.02,            # one service logs ISO-8601 UTC
    "event_time_epoch_default": 0.0003,    # clock not set: 1970-01-01 07:00:00
    "device_missing_web": 0.025,           # fingerprint script blocked
    "device_missing_app": 0.004,
    "ip_missing": 0.012,                   # IP geolocation lookup failed
    "dest_province_missing": 0.015,
    "failed_counter_outage_hours": (199, 205),  # counter down: event hours [199, 205) from window start, all rows null
    "failed_counter_sentinel": 0.001,      # -1 written when the counter timed out
    "account_age_epoch_customers": 0.002,  # profile created_at defaulted to 1970-01-01
    "account_age_negative": 0.0005,        # clock skew gives -1
    "category_variant": 0.03,              # case / spelling variants of categories
    "province_unaccented": 0.04,           # province typed without diacritics
    "province_old_name_customers": 0.15,   # of customers in merged provinces: profile kept old name
}


CATEGORY_VARIANTS = {
    "channel": {"app": ["APP", "App", "mobile_app"], "web": ["WEB", "Web", "website"]},
    "os": {"Android": ["android", "ANDROID", "Android OS"], "iOS": ["ios", "IOS", "iPhone OS"],
           "Windows": ["windows", "WINDOWS", "Win"], "macOS": ["Mac OS X", "macos", "MacOS"]},
    "browser": {"Chrome": ["chrome", "Google Chrome"], "Cốc Cốc": ["Coc Coc", "coccoc"],
                "Edge": ["Microsoft Edge", "edge"], "Safari": ["safari", "SAFARI"],
                "Firefox": ["firefox", "Mozilla Firefox"]},
}
PROVINCE_ALIASES = {
    "TP. Hồ Chí Minh": ["Ho Chi Minh", "TP.HCM", "HCM", "Hồ Chí Minh", "Ho Chi Minh City"],
    "Hà Nội": ["Ha Noi", "Hanoi", "TP. Hà Nội"],
    # names with no accents to strip: typed in another case or with the prefix
    "Gia Lai": ["gia lai", "GIA LAI", "Tỉnh Gia Lai"],
    "An Giang": ["an giang", "AN GIANG", "Tỉnh An Giang"],
}


def strip_accents(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s)
                   if unicodedata.category(ch) != "Mn")


def _province_variant(name: str, rng: np.random.Generator) -> str:
    if name in PROVINCE_ALIASES:
        opts = PROVINCE_ALIASES[name]
        return opts[rng.integers(len(opts))]
    return strip_accents(name)


class _Log:
    def __init__(self):
        self.parts = []

    def add(self, tx_ids, issue, column, clean, raw):
        tx_ids = np.asarray(tx_ids)
        k = len(tx_ids)

        def as_text(v):
            if v is None or np.ndim(v) == 0:
                v = [v] * k
            return pd.Series(list(v), dtype=object).astype("string").to_numpy()

        self.parts.append(pd.DataFrame({
            "transaction_id": tx_ids,
            "issue": issue,
            "column": column,
            "clean_value": as_text(clean),
            "raw_value": as_text(raw),
        }))

    def frame(self):
        f = pd.concat(self.parts, ignore_index=True)
        # every logged change must really change the value, and no cell is logged twice
        same = f["clean_value"].fillna("<NA>") == f["raw_value"].fillna("<NA>")
        same &= f["issue"] != "duplicate_row"
        if same.any():
            raise AssertionError(f"{int(same.sum())} logged changes leave the value unchanged: "
                                 f"{f.loc[same, 'issue'].value_counts().to_dict()}")
        twice = f[f["issue"] != "duplicate_row"].duplicated(["transaction_id", "column"])
        if twice.any():
            raise AssertionError(f"{int(twice.sum())} cells logged twice")
        return f


def inject(truth: pd.DataFrame, seed: int = C.SEED + 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    q = QUALITY
    raw = truth[RAW_COLUMNS].copy()
    for col in ("account_age_days", "failed_attempts_24h", "device_known_days"):
        raw[col] = raw[col].astype("Int32")
    raw["dest_prior_tx_90d"] = raw["dest_prior_tx_90d"].astype("Int32")
    raw = raw.astype({c: "object" for c in ("billing_province", "dest_province", "channel",
                                            "os", "browser", "device_id", "ip_country",
                                            "event_time")})
    n = len(raw)
    tx = raw["transaction_id"].to_numpy()
    log = _Log()

    def rows(rate, mask=None):
        pick = rng.random(n) < rate
        return pick if mask is None else pick & mask

    # --- customer-level profile problems -----------------------------------
    cust = raw["customer_id"].to_numpy()
    ucust, cinv = np.unique(cust, return_inverse=True)
    m_c = len(ucust)

    # profile still shows a pre-merger province
    bp = raw["billing_province"].to_numpy(copy=True)  # clean values, before any change
    merged = {p: v[3] for p, v in C.PROVINCES.items() if v[3]}
    cust_prov = pd.Series(bp).groupby(cinv).first().reindex(range(m_c)).to_numpy()
    old_pick = rng.random(m_c) < q["province_old_name_customers"]
    old_name = np.array([merged[p][rng.integers(len(merged[p]))]
                         if (isinstance(p, str) and p in merged) else None
                         for p in cust_prov], dtype=object)
    use_old = old_pick & pd.notna(old_name)
    # profile typed without accents (or with a city alias)
    unacc = (rng.random(m_c) < q["province_unaccented"]) & ~use_old & pd.notna(cust_prov)
    new_prof = cust_prov.copy()
    new_prof[use_old] = old_name[use_old]
    new_prof[unacc] = [_province_variant(p, rng) for p in cust_prov[unacc]]
    changed_c = use_old | unacc
    m = changed_c[cinv]
    raw.loc[m, "billing_province"] = new_prof[cinv][m]
    issue = np.where(use_old[cinv][m], "province_old_name", "province_spelling")
    for iss in ("province_old_name", "province_spelling"):
        mm = np.flatnonzero(m)[issue == iss]
        log.add(tx[mm], iss, "billing_province", bp[mm], raw["billing_province"].to_numpy()[mm])

    # account opening date defaulted to 1970-01-01 for some profiles
    epoch_c = rng.random(m_c) < q["account_age_epoch_customers"]
    m = epoch_c[cinv]
    event_dates = pd.to_datetime(raw.loc[m, "event_time"]).dt.normalize()
    sentinel = (event_dates - pd.Timestamp("1970-01-01")).dt.days.to_numpy()
    log.add(tx[m], "account_age_epoch_default", "account_age_days",
            raw.loc[m, "account_age_days"].to_numpy(), sentinel)
    raw.loc[m, "account_age_days"] = sentinel

    # --- row-level problems --------------------------------------------------
    m = rows(q["account_age_negative"]) & ~epoch_c[cinv]
    log.add(tx[m], "account_age_negative", "account_age_days",
            raw.loc[m, "account_age_days"].to_numpy(), -1)
    raw.loc[m, "account_age_days"] = -1

    dp = raw["dest_province"].to_numpy(copy=True)
    m_spell = rows(q["province_unaccented"], pd.notna(dp))
    new_vals = [_province_variant(p, rng) for p in dp[m_spell]]
    log.add(tx[m_spell], "province_spelling", "dest_province", dp[m_spell], new_vals)
    raw.loc[m_spell, "dest_province"] = new_vals
    m = rows(q["dest_province_missing"], pd.notna(dp)) & ~m_spell
    log.add(tx[m], "missing_value", "dest_province", dp[m], None)
    raw.loc[m, "dest_province"] = None

    for col, table in CATEGORY_VARIANTS.items():
        vals = raw[col].to_numpy()
        m = rows(q["category_variant"], pd.Series(vals).isin(list(table)).to_numpy())
        new_vals = [table[v][rng.integers(len(table[v]))] for v in vals[m]]
        log.add(tx[m], "category_variant", col, vals[m], new_vals)
        raw.loc[m, col] = new_vals

    web = truth["channel"].to_numpy() == "web"
    m = rows(q["device_missing_web"], web) | rows(q["device_missing_app"], ~web)
    log.add(tx[m], "missing_value", "device_id", raw.loc[m, "device_id"].to_numpy(), None)
    log.add(tx[m], "missing_value", "device_known_days",
            raw.loc[m, "device_known_days"].to_numpy(), None)
    raw.loc[m, "device_id"] = None
    raw.loc[m, "device_known_days"] = pd.NA

    m = rows(q["ip_missing"])
    for col in ("ip_country", "ip_distance_km"):
        log.add(tx[m], "missing_value", col, raw.loc[m, col].to_numpy(), None)
    raw.loc[m, "ip_country"] = None
    raw.loc[m, "ip_distance_km"] = np.nan

    h0, h1 = q["failed_counter_outage_hours"]
    ev_hour = truth["_ts"].to_numpy() // 3600
    m = (ev_hour >= h0) & (ev_hour < h1)
    log.add(tx[m], "missing_outage", "failed_attempts_24h",
            raw.loc[m, "failed_attempts_24h"].to_numpy(), None)
    raw.loc[m, "failed_attempts_24h"] = pd.NA
    m = rows(q["failed_counter_sentinel"]) & ~m
    log.add(tx[m], "sentinel_value", "failed_attempts_24h",
            raw.loc[m, "failed_attempts_24h"].to_numpy(), -1)
    raw.loc[m, "failed_attempts_24h"] = -1

    et = raw["event_time"].to_numpy()
    m = rows(q["event_time_utc_iso"])
    utc = (pd.to_datetime(pd.Series(et[m])) - pd.Timedelta(hours=C.LOCAL_UTC_OFFSET_HOURS))
    new_vals = utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy()
    log.add(tx[m], "time_format_utc", "event_time", et[m], new_vals)
    raw.loc[m, "event_time"] = new_vals
    m2 = rows(q["event_time_epoch_default"]) & ~m
    log.add(tx[m2], "time_epoch_default", "event_time", et[m2], "1970-01-01 07:00:00")
    raw.loc[m2, "event_time"] = "1970-01-01 07:00:00"

    # --- duplicated events (written twice by a retry) ------------------------
    dup = np.flatnonzero(rows(q["duplicate_rows"]))
    log.add(tx[dup], "duplicate_row", "*", None, None)
    order = np.argsort(np.r_[np.arange(n), dup + 0.5], kind="stable")
    raw = pd.concat([raw, raw.iloc[dup]], ignore_index=True).iloc[order].reset_index(drop=True)

    return raw, log.frame()
