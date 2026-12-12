"""Configuration, paths, and strict leakage-prevention guards for modeling."""

from __future__ import annotations

from pathlib import Path

SEED = 20261204

# Dataset scope
WINDOW_START_STR = "2026-09-01 00:00:00"
FRAUD_TYPES = ("TRANSFER", "CASH_OUT")
ALL_TYPES = ("PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT")

# PaySim simulator artefact constants — used ONLY for post-hoc sensitivity
# evaluation, NEVER as model features.
PAYSIM_CAP_AMOUNT = 10_000_000.0

# Chronological split fractions within TRANSFER + CASH_OUT:
#   Train: 0% -> 55%  (model fitting during selection & tuning)
#   Val:   55% -> 70% (feature selection, hyperparameter tuning, threshold calibration)
#   Test:  70% -> 100% (held-out final evaluation; matches the 70/30 reference test horizon)
TRAIN_FRAC = 0.55
VAL_FRAC = 0.15
TEST_FRAC = 0.30

# Columns that MUST NEVER enter any model feature matrix
PAYSIM_LEAKY_COLUMNS = frozenset({
    "step",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFlaggedFraud",
})

IDENTIFIER_AND_TARGET_COLUMNS = frozenset({
    "transaction_id",
    "customer_id",
    "device_id",
    "event_time",
    "isFraud",
})

FORBIDDEN_FEATURE_COLUMNS = PAYSIM_LEAKY_COLUMNS | IDENTIFIER_AND_TARGET_COLUMNS

# Expected cleaned input columns (excluding target)
CLEAN_INPUT_COLUMNS = [
    "transaction_id",
    "event_time",
    "type",
    "amount",
    "customer_id",
    "account_age_days",
    "billing_country",
    "billing_province",
    "dest_province",
    "dest_prior_tx_90d",
    "channel",
    "os",
    "browser",
    "device_id",
    "device_known_days",
    "ip_country",
    "ip_distance_km",
    "failed_attempts_24h",
    "event_time_missing",
    "account_age_missing",
    "dest_province_missing",
    "device_missing",
    "ip_missing",
    "failed_attempts_missing",
]

# Missingness flags produced by data cleaning
MISSING_FLAG_COLUMNS = [
    "event_time_missing",
    "account_age_missing",
    "dest_province_missing",
    "device_missing",
    "ip_missing",
    "failed_attempts_missing",
]

# Causal historical features produced by history.py
HISTORY_COLUMNS = [
    "cust_prior_tx_count",
    "cust_tx_count_1h",
    "cust_tx_count_24h",
    "cust_tx_count_7d",
    "cust_secs_since_last_tx",
    "cust_amount_log_ratio",
    "cust_prior_tc_share",
    "cust_distinct_devices_so_far",
    "device_customers_so_far",
    "device_is_shared",
    "device_prior_tx_24h",
    "device_prior_tx_count",
]

# Paths
DATA_DIR = Path("data")
CLEAN_DATA_PATH = DATA_DIR / "clean" / "transactions_cleaned.parquet"
ASIDE_DATA_PATH = DATA_DIR / "clean" / "paysim_source_columns.parquet"
PREDICTIONS_DIR = DATA_DIR / "predictions"
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports") / "modeling"


def assert_no_leaky_columns(columns) -> None:
    """Fail fast if any forbidden/leaky column is present in a feature list."""
    bad = sorted(set(columns) & FORBIDDEN_FEATURE_COLUMNS)
    if bad:
        raise ValueError(f"Leakage guard triggered: forbidden columns in feature set: {bad}")
    for col in columns:
        low = str(col).lower()
        if any(tok in low for tok in ("balance", "isflagged", "isfraud", "cap_10m", "exact_10m", "is_zero_amount", "day_of_month", "calendar_day")):
            raise ValueError(f"Leakage guard triggered: suspicious feature name '{col}'")
