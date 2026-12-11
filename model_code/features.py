"""Reusable scikit-learn feature engineering transformer and preprocessing pipelines.

Works identically on:
- Full multi-million-row batch DataFrames during training & evaluation.
- A single 1-row DataFrame (or dict) for real-time API inference.

Key guarantees:
1. Strict leakage guard: forbids PaySim balance columns, `step`, `isFlaggedFraud`,
   account IDs, raw entity IDs, calendar day/date, and simulator artefact flags
   (exact 10,000,000 cap or exact 0 amount).
2. Optional input normalization: canonicalizes raw spelling/case variants for
   `channel`, `os`, `browser`, and provinces (reusing `clean_code.reference`)
   so an incoming API payload is cleaned identically to training data.
3. Missingness preservation: keeps explicit failure flags and leaves missing
   numericals as NaN so tree models can split on NaN natively while linear / RF
   pipelines impute using training-set medians learned strictly inside `fit()`.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from clean_code import reference as R
from . import config as C

# ---------------------------------------------------------------------------
# Feature groups (used for ablation study, selection, and documentation)
# ---------------------------------------------------------------------------
FEATURE_GROUPS: dict[str, list[str]] = {
    "transaction_amount": [
        "type",
        "log_amount",
        "log_amount_x_cash_out",
    ],
    "core_context_numeric": [
        "log_account_age",
        "log_device_known_days",
        "device_age_ratio",
        "log_dest_prior_tx_90d",
        "failed_attempts_24h",
        "log_ip_distance",
    ],
    "core_context_flags": [
        "is_young_account",
        "is_new_device",
        "is_new_payee",
        "has_failed_attempts",
        "province_mismatch",
        "ip_foreign",
        "ip_dist_gt_500km",
        "is_billing_abroad",
        "is_web",
        "is_android_app",
    ],
    "core_context_categorical": [
        "channel",
        "os",
        "browser",
    ],
    "missing_flags": list(C.MISSING_FLAG_COLUMNS),
    "time_of_day": [
        "event_hour",
        "event_hour_sin",
        "event_hour_cos",
        "is_night",
    ],
    "device_sharing": [
        "device_customers_so_far",
        "device_is_shared",
    ],
    "behavioral_history": [
        "cust_prior_tx_count",
        "cust_tx_count_1h",
        "cust_tx_count_24h",
        "cust_tx_count_7d",
        "log_cust_secs_since_last_tx",
        "cust_is_first_tx",
        "cust_amount_log_ratio",
        "cust_prior_tc_share",
        "cust_distinct_devices_so_far",
        "device_prior_tx_24h",
        "device_prior_tx_count",
    ],
    "risk_interactions": [
        "risk_signal_count",
        "young_acct_x_cash_out",
        "new_device_x_cash_out",
        "new_payee_x_transfer",
        "shared_dev_x_cash_out",
        "ip_foreign_x_cash_out",
        "new_device_x_new_payee",
        "new_payee_x_night",
        "young_acct_x_shared_dev",
        "new_device_x_failed",
        "new_device_x_ip_foreign",
        "prov_mismatch_x_new_payee",
    ],
    "high_card_geo": [
        "billing_country",
        "ip_country",
        "billing_province",
        "dest_province",
    ],
}

CATEGORICAL_FEATURES = frozenset({
    "type",
    "channel",
    "os",
    "browser",
    "billing_country",
    "ip_country",
    "billing_province",
    "dest_province",
})

ALL_ENGINEERED_FEATURES: list[str] = [
    feat for cols in FEATURE_GROUPS.values() for feat in cols
]


def _normalize_category_series(s: pd.Series, col: str) -> pd.Series:
    table = R.CATEGORIES[col]
    rev = {sp: std for std, spellings in table.items() for sp in spellings}
    mapped = s.astype("string").str.lower().str.strip().map(rev)
    # Keep already-unknown non-null strings as-is so OHE/OE handles them safely at API time
    return mapped.where(mapped.notna(), s.astype("string"))


def _normalize_province_series(s: pd.Series) -> pd.Series:
    table = R.province_lookup()
    vals = s.dropna().unique()
    mapping = {}
    for v in vals:
        if isinstance(v, str):
            hit = table.get(R.province_key(v))
            mapping[v] = hit[0] if hit is not None else v
    return s.map(lambda v: mapping.get(v, v) if isinstance(v, str) else v)


def _to_float_array(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)


class FraudFeatureTransformer(BaseEstimator, TransformerMixin):
    """Stateless row-level feature engineering transformer (sklearn-compatible).

    Transforms cleaned transaction records (plus optional pre-computed historical
    columns from `history.py`) into the engineered feature matrix. Safe to serialize
    with `joblib` and run on a 1-row DataFrame inside a real-time API.

    Parameters
    ----------
    selected_features : list[str] | None
        Ordered subset of engineered feature names to output. If None, outputs all
        engineered features in `ALL_ENGINEERED_FEATURES`.
    include_amount : bool, default=True
        If False, drops `log_amount`, `log_amount_x_cash_out`, and `cust_amount_log_ratio`
        (used for context-only sensitivity benchmarking against the theoretical ceiling).
    normalize_inputs : bool, default=False
        If True, canonicalizes spelling/case variants for categories and provinces
        (useful when serving raw API inputs; already clean for training parquet).
    """

    def __init__(
        self,
        selected_features: list[str] | None = None,
        include_amount: bool = True,
        normalize_inputs: bool = False,
    ) -> None:
        self.selected_features = selected_features
        self.include_amount = include_amount
        self.normalize_inputs = normalize_inputs

    def fit(self, X: pd.DataFrame, y=None) -> "FraudFeatureTransformer":
        # Validate input does not smuggle leaky PaySim columns
        leaky = sorted(set(X.columns) & C.PAYSIM_LEAKY_COLUMNS)
        if leaky:
            raise ValueError(f"Leaky PaySim columns passed to FraudFeatureTransformer: {leaky}")

        feats = list(self.selected_features) if self.selected_features is not None else list(ALL_ENGINEERED_FEATURES)
        if not self.include_amount:
            amount_cols = {"log_amount", "log_amount_x_cash_out", "cust_amount_log_ratio"}
            feats = [f for f in feats if f not in amount_cols]

        unknown = [f for f in feats if f not in ALL_ENGINEERED_FEATURES]
        if unknown:
            raise ValueError(f"Unknown engineered feature names: {unknown}")

        C.assert_no_leaky_columns(feats)
        self.feature_names_out_ = feats
        self.categorical_features_ = [f for f in feats if f in CATEGORICAL_FEATURES]
        self.numeric_features_ = [f for f in feats if f not in CATEGORICAL_FEATURES]
        return self

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.feature_names_out_, dtype=object)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        leaky = sorted(set(X.columns) & C.PAYSIM_LEAKY_COLUMNS)
        if leaky:
            raise ValueError(f"Leaky PaySim columns passed to FraudFeatureTransformer: {leaky}")

        n = len(X)
        idx = X.index
        feats_wanted = getattr(self, "feature_names_out_", None)
        if feats_wanted is None:
            feats_wanted = (
                list(self.selected_features)
                if self.selected_features is not None
                else list(ALL_ENGINEERED_FEATURES)
            )
            if not self.include_amount:
                feats_wanted = [
                    f for f in feats_wanted
                    if f not in {"log_amount", "log_amount_x_cash_out", "cust_amount_log_ratio"}
                ]

        # Helper to safely pull optional column
        def col_or_na(name: str) -> pd.Series:
            if name in X.columns:
                return X[name]
            return pd.Series([np.nan] * n, index=idx)

        # --- Canonicalize categoricals if requested (e.g. raw API calls) ---
        tx_type = col_or_na("type").astype("string").str.upper().str.strip().fillna("unknown")
        is_cash_out = (tx_type == "CASH_OUT").to_numpy(dtype=np.float32)
        is_transfer = (tx_type == "TRANSFER").to_numpy(dtype=np.float32)

        channel = col_or_na("channel")
        os_col = col_or_na("os")
        browser = col_or_na("browser")
        bp = col_or_na("billing_province")
        dp = col_or_na("dest_province")
        if self.normalize_inputs:
            channel = _normalize_category_series(channel, "channel")
            os_col = _normalize_category_series(os_col, "os")
            browser = _normalize_category_series(browser, "browser")
            bp = _normalize_province_series(bp)
            dp = _normalize_province_series(dp)
        else:
            channel = channel.astype("string")
            os_col = os_col.astype("string")
            browser = browser.astype("string")

        bc = col_or_na("billing_country").astype("string")
        ipc = col_or_na("ip_country").astype("string")

        # --- Transaction & Amount (NO 10M-cap or zero-amount flags!) ---
        amount = _to_float_array(col_or_na("amount"))
        log_amount = np.log1p(np.maximum(amount, 0.0)).astype(np.float32)
        log_amount[np.isnan(amount)] = np.nan
        log_amount_x_cash_out = (log_amount * is_cash_out).astype(np.float32)

        # --- Time-of-day ONLY (NEVER calendar day/date!) ---
        if "event_time" in X.columns:
            et_raw = X["event_time"]
            if self.normalize_inputs and not pd.api.types.is_datetime64_any_dtype(et_raw):
                s = et_raw.astype("string")
                is_utc = s.str.endswith("Z").fillna(False)
                local_dt = pd.to_datetime(s.where(~is_utc), errors="coerce")
                utc_dt = pd.to_datetime(s.where(is_utc).str.rstrip("Z"), errors="coerce") + pd.Timedelta(hours=7)
                et = local_dt.where(~is_utc, utc_dt)
                # Guard against 1970 Unix epoch default
                et = et.where(et.dt.year >= 2000, pd.NaT)
            else:
                et = pd.to_datetime(et_raw, errors="coerce")
            event_hour = et.dt.hour.to_numpy(dtype=np.float32)
        elif "event_hour" in X.columns:
            event_hour = _to_float_array(X["event_hour"]).astype(np.float32)
        else:
            event_hour = np.full(n, np.nan, dtype=np.float32)

        hour_valid = ~np.isnan(event_hour)
        angle = 2.0 * np.pi * np.where(hour_valid, event_hour, 0.0) / 24.0
        event_hour_sin = np.where(hour_valid, np.sin(angle), np.nan).astype(np.float32)
        event_hour_cos = np.where(hour_valid, np.cos(angle), np.nan).astype(np.float32)
        is_night = np.where(hour_valid, (event_hour < 6.0).astype(np.float32), np.nan).astype(np.float32)

        # --- Account & Device age ---
        acct_age = _to_float_array(col_or_na("account_age_days"))
        acct_age = np.where(acct_age < 0, np.nan, acct_age)
        log_account_age = np.log1p(acct_age).astype(np.float32)
        is_young_account = np.where(~np.isnan(acct_age), (acct_age < 30.0).astype(np.float32), np.nan).astype(np.float32)

        dev_days = _to_float_array(col_or_na("device_known_days"))
        dev_days = np.where(dev_days < 0, np.nan, dev_days)
        log_device_known_days = np.log1p(dev_days).astype(np.float32)
        is_new_device = np.where(~np.isnan(dev_days), (dev_days == 0.0).astype(np.float32), np.nan).astype(np.float32)

        both_age = (~np.isnan(dev_days)) & (~np.isnan(acct_age))
        device_age_ratio = np.where(
            both_age,
            np.clip(dev_days / (acct_age + 1.0), 0.0, 1.0),
            np.nan,
        ).astype(np.float32)

        # --- Payee history ---
        dest_prior = _to_float_array(col_or_na("dest_prior_tx_90d"))
        dest_prior = np.where(dest_prior < 0, np.nan, dest_prior)
        log_dest_prior = np.log1p(dest_prior).astype(np.float32)
        is_new_payee = np.where(~np.isnan(dest_prior), (dest_prior == 0.0).astype(np.float32), np.nan).astype(np.float32)

        # --- Failed authentication attempts ---
        failed = _to_float_array(col_or_na("failed_attempts_24h"))
        failed = np.where(failed < 0, np.nan, failed).astype(np.float32)
        has_failed = np.where(~np.isnan(failed), (failed >= 1.0).astype(np.float32), np.nan).astype(np.float32)

        # --- Geographic & IP risk signals ---
        bp_str = bp.astype("string")
        dp_str = dp.astype("string")
        prov_both = (bp_str.notna() & dp_str.notna()).to_numpy()
        prov_diff = (bp_str != dp_str).fillna(False).to_numpy(dtype=np.float32)
        province_mismatch = np.where(prov_both, prov_diff, np.nan).astype(np.float32)

        ip_both = (bc.notna() & ipc.notna()).to_numpy()
        ip_diff = (ipc != bc).fillna(False).to_numpy(dtype=np.float32)
        ip_foreign = np.where(ip_both, ip_diff, np.nan).astype(np.float32)

        bc_valid = bc.notna().to_numpy()
        bc_abroad = (bc != "VN").fillna(False).to_numpy(dtype=np.float32)
        is_billing_abroad = np.where(bc_valid, bc_abroad, np.nan).astype(np.float32)

        ip_dist = _to_float_array(col_or_na("ip_distance_km"))
        ip_dist = np.where(ip_dist < 0, np.nan, ip_dist)
        log_ip_distance = np.log1p(ip_dist).astype(np.float32)
        ip_dist_gt_500km = np.where(~np.isnan(ip_dist), (ip_dist > 500.0).astype(np.float32), np.nan).astype(np.float32)

        # --- Channel / OS flags ---
        is_web = (channel == "web").fillna(False).to_numpy(dtype=np.float32)
        is_android_app = ((channel == "app") & (os_col == "Android")).fillna(False).to_numpy(dtype=np.float32)

        # Browser: distinct 'app_none' when app session (not a failure!)
        browser_clean = browser.copy()
        is_app_mask = (channel == "app").fillna(False)
        browser_clean = browser_clean.where(~(is_app_mask & browser_clean.isna()), "app_none")

        # --- Explicit Missingness Flags (infer cleanly if omitted in API payload) ---
        def get_flag(flag_name: str, inferred: np.ndarray) -> np.ndarray:
            if flag_name in X.columns:
                return X[flag_name].fillna(False).to_numpy(dtype=np.float32)
            return inferred.astype(np.float32)

        event_time_missing = get_flag("event_time_missing", ~hour_valid)
        account_age_missing = get_flag("account_age_missing", np.isnan(acct_age))
        dest_province_missing = get_flag(
            "dest_province_missing",
            dp_str.isna().to_numpy() & tx_type.isin(["PAYMENT", "TRANSFER", "CASH_OUT"]).to_numpy(),
        )
        device_missing = get_flag("device_missing", np.isnan(dev_days))
        ip_missing = get_flag("ip_missing", ipc.isna().to_numpy() | np.isnan(ip_dist))
        failed_attempts_missing = get_flag("failed_attempts_missing", np.isnan(failed))

        # --- Historical / Behavioral features (from history.py or OnlineFeatureStore) ---
        cust_prior_tx_count = _to_float_array(col_or_na("cust_prior_tx_count")).astype(np.float32)
        cust_tx_count_1h = _to_float_array(col_or_na("cust_tx_count_1h")).astype(np.float32)
        cust_tx_count_24h = _to_float_array(col_or_na("cust_tx_count_24h")).astype(np.float32)
        cust_tx_count_7d = _to_float_array(col_or_na("cust_tx_count_7d")).astype(np.float32)

        secs_last = _to_float_array(col_or_na("cust_secs_since_last_tx"))
        log_cust_secs_since_last_tx = np.log1p(np.maximum(secs_last, 0.0)).astype(np.float32)
        log_cust_secs_since_last_tx[np.isnan(secs_last)] = np.nan
        cust_is_first_tx = np.where(
            ~np.isnan(cust_prior_tx_count),
            (cust_prior_tx_count == 0.0).astype(np.float32),
            np.nan,
        ).astype(np.float32)

        cust_amount_log_ratio = _to_float_array(col_or_na("cust_amount_log_ratio")).astype(np.float32)
        cust_prior_tc_share = _to_float_array(col_or_na("cust_prior_tc_share")).astype(np.float32)
        cust_distinct_devices_so_far = _to_float_array(col_or_na("cust_distinct_devices_so_far")).astype(np.float32)

        device_customers_so_far = _to_float_array(col_or_na("device_customers_so_far")).astype(np.float32)
        if "device_is_shared" in X.columns:
            device_is_shared = _to_float_array(X["device_is_shared"]).astype(np.float32)
        else:
            device_is_shared = np.where(
                ~np.isnan(device_customers_so_far),
                (device_customers_so_far >= 2.0).astype(np.float32),
                np.nan,
            ).astype(np.float32)
        device_prior_tx_24h = _to_float_array(col_or_na("device_prior_tx_24h")).astype(np.float32)
        device_prior_tx_count = _to_float_array(col_or_na("device_prior_tx_count")).astype(np.float32)

        # --- Composite & Domain Signal Interactions ---
        def z0(arr: np.ndarray) -> np.ndarray:
            return np.where(np.isnan(arr), 0.0, arr).astype(np.float32)

        nd0 = z0(is_new_device)
        np0 = z0(is_new_payee)
        nt0 = z0(is_night)
        fa0 = z0(has_failed)
        ya0 = z0(is_young_account)
        ipf0 = z0(ip_foreign)
        sd0 = z0(device_is_shared)
        pm0 = z0(province_mismatch)

        risk_signal_count = (nd0 + np0 + nt0 + fa0 + ya0 + ipf0 + sd0).astype(np.float32)

        all_cols: dict[str, Any] = {
            # transaction_amount
            "type": tx_type.astype(str),
            "log_amount": log_amount,
            "log_amount_x_cash_out": log_amount_x_cash_out,
            # core_context_numeric
            "log_account_age": log_account_age,
            "log_device_known_days": log_device_known_days,
            "device_age_ratio": device_age_ratio,
            "log_dest_prior_tx_90d": log_dest_prior,
            "failed_attempts_24h": failed,
            "log_ip_distance": log_ip_distance,
            # core_context_flags
            "is_young_account": is_young_account,
            "is_new_device": is_new_device,
            "is_new_payee": is_new_payee,
            "has_failed_attempts": has_failed,
            "province_mismatch": province_mismatch,
            "ip_foreign": ip_foreign,
            "ip_dist_gt_500km": ip_dist_gt_500km,
            "is_billing_abroad": is_billing_abroad,
            "is_web": is_web,
            "is_android_app": is_android_app,
            # core_context_categorical
            "channel": channel.fillna("unknown").astype(str),
            "os": os_col.fillna("unknown").astype(str),
            "browser": browser_clean.fillna("unknown").astype(str),
            # missing_flags
            "event_time_missing": event_time_missing,
            "account_age_missing": account_age_missing,
            "dest_province_missing": dest_province_missing,
            "device_missing": device_missing,
            "ip_missing": ip_missing,
            "failed_attempts_missing": failed_attempts_missing,
            # time_of_day
            "event_hour": event_hour,
            "event_hour_sin": event_hour_sin,
            "event_hour_cos": event_hour_cos,
            "is_night": is_night,
            # device_sharing
            "device_customers_so_far": device_customers_so_far,
            "device_is_shared": device_is_shared,
            # behavioral_history
            "cust_prior_tx_count": cust_prior_tx_count,
            "cust_tx_count_1h": cust_tx_count_1h,
            "cust_tx_count_24h": cust_tx_count_24h,
            "cust_tx_count_7d": cust_tx_count_7d,
            "log_cust_secs_since_last_tx": log_cust_secs_since_last_tx,
            "cust_is_first_tx": cust_is_first_tx,
            "cust_amount_log_ratio": cust_amount_log_ratio,
            "cust_prior_tc_share": cust_prior_tc_share,
            "cust_distinct_devices_so_far": cust_distinct_devices_so_far,
            "device_prior_tx_24h": device_prior_tx_24h,
            "device_prior_tx_count": device_prior_tx_count,
            # risk_interactions
            "risk_signal_count": risk_signal_count,
            "young_acct_x_cash_out": (ya0 * is_cash_out).astype(np.float32),
            "new_device_x_cash_out": (nd0 * is_cash_out).astype(np.float32),
            "new_payee_x_transfer": (np0 * is_transfer).astype(np.float32),
            "shared_dev_x_cash_out": (sd0 * is_cash_out).astype(np.float32),
            "ip_foreign_x_cash_out": (ipf0 * is_cash_out).astype(np.float32),
            "new_device_x_new_payee": (nd0 * np0).astype(np.float32),
            "new_payee_x_night": (np0 * nt0).astype(np.float32),
            "young_acct_x_shared_dev": (ya0 * sd0).astype(np.float32),
            "new_device_x_failed": (nd0 * fa0).astype(np.float32),
            "new_device_x_ip_foreign": (nd0 * ipf0).astype(np.float32),
            "prov_mismatch_x_new_payee": (pm0 * np0).astype(np.float32),
            # high_card_geo
            "billing_country": bc.fillna("unknown").astype(str),
            "ip_country": ipc.fillna("unknown").astype(str),
            "billing_province": bp.astype("string").fillna("unknown").astype(str),
            "dest_province": dp.astype("string").fillna("unknown").astype(str),
        }

        return pd.DataFrame({f: all_cols[f] for f in feats_wanted}, index=idx)


def build_preprocessor(
    selected_features: Iterable[str],
    mode: str = "linear",
) -> ColumnTransformer:
    """Build a model-appropriate scikit-learn ColumnTransformer.

    Parameters
    ----------
    selected_features : Iterable[str]
        Engineered feature names coming out of `FraudFeatureTransformer`.
    mode : {'linear', 'rf', 'gbdt'}
        - 'linear': Median imputation + StandardScaler for numericals, OneHotEncoder for categoricals.
        - 'rf':     Median imputation for numericals (no scaling needed), OneHotEncoder (dense) for categoricals.
        - 'gbdt':   Preserves NaNs natively for numericals (passthrough), OrdinalEncoder for categoricals.
    """
    feats = list(selected_features)
    C.assert_no_leaky_columns(feats)
    cat_cols = [f for f in feats if f in CATEGORICAL_FEATURES]
    num_cols = [f for f in feats if f not in CATEGORICAL_FEATURES]

    transformers = []
    if num_cols:
        if mode == "linear":
            num_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])
        elif mode == "rf":
            num_pipe = SimpleImputer(strategy="median")
        elif mode == "gbdt":
            num_pipe = "passthrough"
        else:
            raise ValueError(f"Unknown preprocessor mode: {mode}")
        transformers.append(("num", num_pipe, num_cols))

    if cat_cols:
        # Use 'unknown' (never 'missing') so OHE outputs like `dest_province_unknown`
        # never collide with boolean missingness flags such as `dest_province_missing`.
        if mode == "linear":
            cat_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=100, sparse_output=False)),
            ])
        elif mode == "rf":
            cat_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=100, sparse_output=False)),
            ])
        elif mode == "gbdt":
            cat_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                (
                    "ohe",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        min_frequency=100,
                        sparse_output=False,
                        dtype=np.float32,
                    ),
                ),
            ])
        transformers.append(("cat", cat_pipe, cat_cols))

    ct = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    if mode in ("gbdt", "rf", "linear"):
        ct.set_output(transform="pandas")
    return ct


def build_feature_pipeline(
    selected_features: list[str],
    mode: str = "linear",
    include_amount: bool = True,
    normalize_inputs: bool = True,
) -> Pipeline:
    """Build a standalone reusable scikit-learn feature pipeline for downstream evaluation and API serving."""
    return Pipeline([
        (
            "engineer",
            FraudFeatureTransformer(
                selected_features=selected_features,
                include_amount=include_amount,
                normalize_inputs=normalize_inputs,
            ),
        ),
        ("preprocess", build_preprocessor(selected_features, mode=mode)),
    ])
