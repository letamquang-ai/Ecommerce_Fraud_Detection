"""Clean the merged raw dataset.

Run from the repository root:
    python -m clean_code.clean

Reads   data/raw/transactions_raw.parquet
Writes  data/clean/transactions_cleaned.parquet   one row per transaction, model-ready columns
        data/clean/paysim_source_columns.parquet the PaySim columns that are not features, by transaction_id
        data/clean/cleaning_log.parquet          every changed cell: rule, column, value before and after
        reports/data_cleaning/cleaning_results.json  counts per rule and the before/after profile

Every rule is decided from what the raw file itself shows (the evidence is
recorded next to each rule in the results file), never from the generator.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import reference as R

WINDOW_START = pd.Timestamp("2026-09-01 00:00:00")   # step 1 starts here (data dictionary)
WINDOW_END = pd.Timestamp("2026-10-02 00:00:00")
LOCAL_UTC_OFFSET = pd.Timedelta(hours=7)
DAY_S = 86_400

ASIDE = ["step", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
         "oldbalanceDest", "newbalanceDest", "isFlaggedFraud"]
COUNTERPARTY_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT"]   # types that have a destination
CLEAN_COLUMNS = [
    "transaction_id", "event_time", "type", "amount", "customer_id",
    "account_age_days", "billing_country", "billing_province", "dest_province",
    "dest_prior_tx_90d", "channel", "os", "browser", "device_id", "device_known_days",
    "ip_country", "ip_distance_km", "failed_attempts_24h",
    "event_time_missing", "account_age_missing", "dest_province_missing",
    "device_missing", "ip_missing", "failed_attempts_missing",
    "isFraud",
]
PROFILE_COLUMNS = ["event_time", "account_age_days", "billing_province", "dest_province",
                   "channel", "os", "browser", "device_id", "device_known_days",
                   "ip_country", "ip_distance_km", "failed_attempts_24h"]


class Log:
    """Every changed cell, plus a count and the evidence for each rule."""

    def __init__(self):
        self.parts: list[pd.DataFrame] = []
        self.rules: dict[str, dict] = {}

    def cells(self, rule, column, tx, before, after):
        k = len(tx)
        if k == 0:
            return

        def text(v):
            if v is None or np.ndim(v) == 0:
                v = [v] * k
            return pd.Series(list(v), dtype=object).astype("string").to_numpy()

        self.parts.append(pd.DataFrame({"transaction_id": np.asarray(tx), "rule": rule,
                                        "column": column, "before": text(before),
                                        "after": text(after)}))

    def rule(self, name, **info):
        self.rules.setdefault(name, {}).update(info)

    def frame(self) -> pd.DataFrame:
        return pd.concat(self.parts, ignore_index=True)


def step_date(step: pd.Series) -> pd.Series:
    return (WINDOW_START + pd.to_timedelta(step.astype("int64") - 1, unit="h")).dt.normalize()


def profile(df: pd.DataFrame) -> dict:
    """What a column looks like: missing cells, distinct values, values outside the valid range."""
    out = {"rows": int(len(df)), "duplicate_transaction_ids": int(df["transaction_id"].duplicated().sum())}
    for c in PROFILE_COLUMNS:
        s = df[c]
        d = {"missing": int(s.isna().sum()), "distinct": int(s.nunique())}
        if c in ("billing_province", "dest_province"):
            d["not_a_current_province"] = int((s.notna() & ~s.isin(R.PROVINCES)).sum())
        elif c in R.CATEGORIES:
            d["not_a_standard_value"] = int((s.notna() & ~s.isin(list(R.CATEGORIES[c]))).sum())
        elif c == "event_time":
            t = s if pd.api.types.is_datetime64_any_dtype(s) else pd.to_datetime(s, errors="coerce", format="%Y-%m-%d %H:%M:%S")
            d["not_local_time_in_window"] = int((s.notna() & ~((t >= WINDOW_START) & (t < WINDOW_END))).sum())
        elif c in ("account_age_days", "device_known_days", "failed_attempts_24h", "ip_distance_km"):
            d["negative"] = int((s < 0).sum())
            d["max"] = float(s.max())
        out[c] = d
    return out


# ---------------------------------------------------------------------------
# rules
# ---------------------------------------------------------------------------
def drop_duplicates(raw: pd.DataFrame, log: Log) -> pd.DataFrame:
    dup_id = raw["transaction_id"].duplicated()
    dup_row = raw.duplicated()
    # a repeated id is always a repeated row: the event was written twice, nothing differs
    if not (dup_id == dup_row).all():
        raise AssertionError("some repeated transaction ids carry different values")
    first = raw.index[dup_id] - 1
    adjacent = float((raw.loc[first, "transaction_id"].to_numpy()
                      == raw.loc[dup_id, "transaction_id"].to_numpy()).mean()) if dup_id.any() else 1.0
    log.cells("duplicate_row", "*", raw.loc[dup_id, "transaction_id"], "row", None)
    log.rule("duplicate_row", rows_removed=int(dup_id.sum()),
             fraud_rows_removed=int(raw.loc[dup_id, "isFraud"].sum()),
             share_right_after_first_copy=round(adjacent, 4))
    return raw.loc[~dup_id].reset_index(drop=True)


def fix_event_time(df: pd.DataFrame, log: Log) -> None:
    s = df["event_time"].astype("string")
    sd = step_date(df["step"])
    is_utc = s.str.endswith("Z").fillna(False).to_numpy()
    local = pd.to_datetime(s.where(~is_utc), format="%Y-%m-%d %H:%M:%S", errors="coerce")
    utc = pd.to_datetime(s.where(is_utc).str.rstrip("Z"), format="%Y-%m-%dT%H:%M:%S", errors="coerce")
    in_window = (local >= WINDOW_START) & (local < WINDOW_END)
    epoch = (s == "1970-01-01 07:00:00").fillna(False).to_numpy()
    unknown = ~is_utc & ~in_window.to_numpy() & ~epoch
    if unknown.any():
        raise AssertionError(f"{int(unknown.sum())} event times in an unknown form")

    # Evidence that the 'Z' rows are UTC: the date of an event matches the day of its
    # step for every local row; the 'Z' rows match only once shifted by +7 hours.
    shifted = utc + LOCAL_UTC_OFFSET
    log.rule("time_utc_to_local", rows=int(is_utc.sum()),
             local_rows_date_matches_step=round(float((local[in_window].dt.normalize() == sd[in_window]).mean()), 4),
             utc_rows_date_matches_step_as_written=round(float((utc[is_utc].dt.normalize() == sd[is_utc]).mean()), 4),
             utc_rows_date_matches_step_after_plus_7h=round(float((shifted[is_utc].dt.normalize() == sd[is_utc]).mean()), 4))
    # 1970-01-01 07:00:00 is the Unix epoch (0 seconds) shown in UTC+7: a clock that was not set
    log.rule("time_epoch_default", rows=int(epoch.sum()),
             note="1970-01-01 07:00:00 is time zero of the Unix clock in UTC+7; the hour cannot be recovered")

    out = local.where(~pd.Series(is_utc, index=df.index), shifted)
    out[epoch] = pd.NaT
    log.cells("time_utc_to_local", "event_time", df.loc[is_utc, "transaction_id"], s[is_utc],
              out[is_utc].dt.strftime("%Y-%m-%d %H:%M:%S"))
    log.cells("time_epoch_default", "event_time", df.loc[epoch, "transaction_id"], s[epoch], None)
    df["event_time"] = out.astype("datetime64[s]")
    ok = df["event_time"].notna()
    if not (df.loc[ok, "event_time"].dt.normalize() == sd[ok]).all():
        raise AssertionError("an event date disagrees with its step after cleaning")
    df["event_time_missing"] = df["event_time"].isna()


def fix_account_age(df: pd.DataFrame, log: Log) -> None:
    age = df["account_age_days"].astype("Float64")
    sd = step_date(df["step"])
    days_since_1970 = (sd - pd.Timestamp("1970-01-01")).dt.days
    epoch = (age == days_since_1970).fillna(False).to_numpy()
    negative = (age < 0).fillna(False).to_numpy()
    valid_max = int(age[~epoch & ~negative].max())
    log.rule("account_age_epoch_default", rows=int(epoch.sum()),
             customers=int(df.loc[epoch, "customer_id"].nunique()),
             largest_other_value=valid_max,
             note="the age equals the days from 1970-01-01 to the event date: the opening date was left at the Unix epoch")

    # Age is whole days since opening, so every valid row bounds the opening time:
    # ts - (age+1) days < opened <= ts - age days. Intersect the bounds per customer.
    ts = (df["event_time"] - WINDOW_START).dt.total_seconds()
    good = ~epoch & ~negative & ts.notna().to_numpy()
    a = age.to_numpy(dtype="float64", na_value=np.nan)
    lo = pd.Series(ts - (a + 1) * DAY_S)[good].groupby(df.loc[good, "customer_id"]).max()
    hi = pd.Series(ts - a * DAY_S)[good].groupby(df.loc[good, "customer_id"]).min()
    if (lo >= hi).any():
        raise AssertionError(f"{int((lo >= hi).sum())} customers have ages that disagree with each other")

    cust = df.loc[negative, "customer_id"]
    t = ts[negative]
    age_lo = np.floor((t - hi.reindex(cust).to_numpy()) / DAY_S)       # opened as late as possible
    age_hi = np.floor((t - lo.reindex(cust).to_numpy() - 1e-9) / DAY_S)  # opened as early as possible
    exact = (age_lo == age_hi).to_numpy()
    new = pd.array(np.where(exact, age_lo, np.nan), dtype="Float64").astype("Int32")
    log.rule("account_age_negative", rows=int(negative.sum()),
             recovered_from_same_customer=int(exact.sum()),
             set_missing=int((~exact).sum()),
             note="-1 is impossible; the age is recovered when the customer's other rows pin it to one value")
    tx = df["transaction_id"]
    log.cells("account_age_epoch_default", "account_age_days", tx[epoch], age[epoch], None)
    log.cells("account_age_negative", "account_age_days", tx[negative], age[negative], new)
    out = df["account_age_days"].astype("Int32").copy()
    out[epoch] = pd.NA
    out[negative] = new
    df["account_age_days"] = out
    df["account_age_missing"] = out.isna()


def fix_provinces(df: pd.DataFrame, log: Log) -> None:
    table = R.province_lookup()
    for col in ("billing_province", "dest_province"):
        s = df[col]
        vals = s.dropna().unique()
        mapped = {v: table.get(R.province_key(v)) for v in vals}
        unknown = [v for v, m in mapped.items() if m is None]
        if unknown:
            raise AssertionError(f"{col}: unknown province names {unknown[:10]}")
        new = s.map(lambda v: mapped[v][0] if isinstance(v, str) else v)
        how = s.map(lambda v: mapped[v][1] if isinstance(v, str) else None)
        changed = (s.notna() & (new != s)).fillna(False).to_numpy()
        old = changed & (how == "pre_merger").to_numpy()
        spell = changed & ~old
        tx = df["transaction_id"]
        log.cells("province_pre_merger", col, tx[old], s[old], new[old])
        log.cells("province_spelling", col, tx[spell], s[spell], new[spell])
        log.rule(f"province_{col}", pre_merger_rows=int(old.sum()), spelling_rows=int(spell.sum()),
                 raw_distinct=int(len(vals)), clean_distinct=int(new.nunique()))
        df[col] = new
    has_dest = df["type"].isin(COUNTERPARTY_TYPES).to_numpy()
    df["dest_province_missing"] = df["dest_province"].isna().to_numpy() & has_dest
    log.rule("dest_province_missing", rows=int(df["dest_province_missing"].sum()),
             note="empty for CASH_IN and DEBIT by design (no counterparty); flagged only where a counterparty exists")


def fix_categories(df: pd.DataFrame, log: Log) -> None:
    for col, table in R.CATEGORIES.items():
        rev = {sp: std for std, spellings in table.items() for sp in spellings}
        s = df[col]
        key = s.str.lower().str.strip()
        new = key.map(rev)
        unknown = s.notna() & new.isna()
        if unknown.any():
            raise AssertionError(f"{col}: unknown values {s[unknown].unique()[:10]}")
        new = new.where(s.notna(), None)
        changed = (s.notna() & (new != s)).fillna(False).to_numpy()
        log.cells("category_variant", col, df.loc[changed, "transaction_id"], s[changed], new[changed])
        log.rule(f"category_{col}", rows=int(changed.sum()), raw_distinct=int(s.nunique()),
                 clean_distinct=int(new.nunique()))
        df[col] = new.astype("string")


def fix_failed_attempts(df: pd.DataFrame, log: Log) -> None:
    s = df["failed_attempts_24h"].astype("Int32")
    neg = (s < 0).fillna(False).to_numpy()
    log.cells("failed_attempts_sentinel", "failed_attempts_24h", df.loc[neg, "transaction_id"], s[neg], None)
    s[neg] = pd.NA
    df["failed_attempts_24h"] = s
    # where the counter was empty: by local hour
    miss_raw = df["failed_attempts_24h"].isna().to_numpy() & ~neg
    hours = df.loc[miss_raw, "event_time"].dt.floor("h").value_counts()
    full_hours = hours[hours > 1000]
    log.rule("failed_attempts_sentinel", rows=int(neg.sum()),
             note="-1 is not a count: a timeout marker, set to missing")
    log.rule("failed_attempts_outage", rows=int(miss_raw.sum()),
             rows_in_outage_hours=int(full_hours.sum()),
             outage_hours=[str(h) for h in sorted(full_hours.index)],
             note="all missing counts fall in a few consecutive hours: the counter service was down; left missing")
    df["failed_attempts_missing"] = df["failed_attempts_24h"].isna()


def flag_lookups(df: pd.DataFrame, log: Log) -> None:
    dm = df["device_id"].isna()
    if not (dm == df["device_known_days"].isna()).all():
        raise AssertionError("device id and device age are not missing together")
    im = df["ip_country"].isna()
    if not (im == df["ip_distance_km"].isna()).all():
        raise AssertionError("IP country and IP distance are not missing together")
    df["device_missing"] = dm
    df["ip_missing"] = im
    web = df["channel"] == "web"
    log.rule("device_missing", rows=int(dm.sum()),
             share_web=round(float(dm[web].mean()), 4), share_app=round(float(dm[~web].mean()), 4),
             note="the fingerprint failed (more often on web, where scripts get blocked); left missing")
    log.rule("ip_missing", rows=int(im.sum()), note="IP geolocation failed; left missing")


def consistency(df: pd.DataFrame) -> dict:
    """Rules a clean row must satisfy; counts of rows that break them."""
    app = df["channel"] == "app"
    return {
        "device_known_days_over_account_age": int((df["device_known_days"] > df["account_age_days"]).sum()),
        "browser_on_app_session": int((app & df["browser"].notna()).sum()),
        "browser_missing_on_web": int((~app & df["browser"].isna()).sum()),
        "billing_province_missing_in_vn": int(((df["billing_country"] == "VN") & df["billing_province"].isna()).sum()),
        "dest_on_cash_in_or_debit": int((~df["type"].isin(COUNTERPARTY_TYPES) & df["dest_province"].notna()).sum()),
        "ip_distance_zero_but_foreign": int(((df["ip_country"] != df["billing_country"]) & df["ip_country"].notna()
                                             & (df["ip_distance_km"] == 0)).sum()),
        "amount_zero": int((df["amount"] == 0).sum()),
        "amount_zero_fraud": int(((df["amount"] == 0) & (df["isFraud"] == 1)).sum()),
    }


def effects(raw: pd.DataFrame, out: pd.DataFrame) -> dict:
    """What the cleaning changes in the numbers an analysis would read (TRANSFER and CASH_OUT)."""
    res = {}
    for name, df in (("raw", raw), ("clean", out)):
        s = df[df["type"].isin(["TRANSFER", "CASH_OUT"])]
        base = float(s["isFraud"].mean())
        if name == "raw":   # as a first look reads it: every time taken as written
            hour = pd.to_datetime(s["event_time"].str.replace("T", " ").str.rstrip("Z"),
                                  format="%Y-%m-%d %H:%M:%S").dt.hour
        else:
            hour = s["event_time"].dt.hour
        night = hour.between(0, 5)
        r = {"rows": int(len(s)), "fraud": int(s["isFraud"].sum()), "fraud_rate": round(base, 6),
             "night_lift": round(float(s.loc[night, "isFraud"].mean()) / base, 3)}
        for col in ("channel", "os"):
            g = s.groupby(col, observed=True)["isFraud"].agg(["size", "mean"])
            r[col] = {str(k): {"rows": int(v["size"]), "fraud_rate": round(float(v["mean"]), 5)}
                      for k, v in g.iterrows()}
        res[name] = r
    return res


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    log = Log()
    before = profile(raw)
    df = drop_duplicates(raw, log)
    fix_event_time(df, log)
    fix_account_age(df, log)
    fix_provinces(df, log)
    fix_categories(df, log)
    fix_failed_attempts(df, log)
    flag_lookups(df, log)
    aside = df[["transaction_id"] + ASIDE].copy()
    out = df[CLEAN_COLUMNS].copy()
    results = {"rules": log.rules, "before": before, "after": profile(out),
               "consistency_after": consistency(out), "effects": effects(raw, out),
               "rows": {"raw": int(len(raw)), "clean": int(len(out)),
                        "fraud_raw": int(raw["isFraud"].sum()), "fraud_clean": int(out["isFraud"].sum())},
               "columns_set_aside": ASIDE}
    return out, aside, log.frame(), results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports/data_cleaning")
    args = ap.parse_args()
    t0 = time.time()
    raw = pd.read_parquet(Path(args.data) / "raw" / "transactions_raw.parquet")
    out, aside, log, results = clean(raw)
    d = Path(args.data) / "clean"
    d.mkdir(parents=True, exist_ok=True)
    out.to_parquet(d / "transactions_cleaned.parquet", index=False)
    aside.to_parquet(d / "paysim_source_columns.parquet", index=False)
    log.to_parquet(d / "cleaning_log.parquet", index=False)
    results["changed_cells_by_rule"] = log.groupby(["rule", "column"]).size().astype(int).reset_index(
        name="cells").to_dict(orient="records")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "cleaning_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(results["rules"], indent=2, ensure_ascii=False, default=str))
    print(json.dumps(results["consistency_after"], indent=2))
    print(f"{len(out):,} clean rows, {len(log):,} logged changes, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
