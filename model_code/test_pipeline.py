"""Unit and parity tests for feature engineering and real-time inference.

Run from repository root:
    python -m model_code.test_pipeline
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .features import ALL_ENGINEERED_FEATURES, FraudFeatureTransformer, build_feature_pipeline
from .history import OnlineFeatureStore, compute_historical_features
from .inference import FraudModelScorer


def _make_synthetic_batch(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    base_time = pd.Timestamp("2026-09-01 00:00:00")
    secs = np.sort(rng.integers(0, 15 * 86_400, size=n))
    event_times = [base_time + pd.Timedelta(seconds=int(s)) for s in secs]
    # Include a couple NaT event times and missing device/IP/account_age
    if n > 17:
        event_times[17] = pd.NaT
    if n > 95:
        event_times[95] = pd.NaT

    customers = [f"CUS{int(c):07d}" for c in rng.integers(1, 25, size=n)]
    devices = [f"{int(d):016x}" for d in rng.integers(1, 18, size=n)]
    if n > 10:
        devices[10] = None
    if n > 55:
        devices[55] = None

    types = rng.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"], size=n)
    channels = rng.choice(["app", "web"], size=n, p=[0.8, 0.2])
    oses = [rng.choice(["Android", "iOS"]) if ch == "app" else rng.choice(["Windows", "macOS"]) for ch in channels]
    browsers = [None if ch == "app" else rng.choice(["Chrome", "Cốc Cốc", "Safari"]) for ch in channels]

    df = pd.DataFrame({
        "transaction_id": [f"TX{i:010d}" for i in range(n)],
        "event_time": pd.to_datetime(event_times),
        "type": types,
        "amount": rng.lognormal(11.0, 1.2, size=n).round(2),
        "customer_id": customers,
        "account_age_days": pd.array(rng.integers(0, 1500, size=n), dtype="Int32"),
        "billing_country": rng.choice(["VN", "US"], size=n, p=[0.95, 0.05]),
        "billing_province": rng.choice(["Hà Nội", "TP. Hồ Chí Minh", "Đà Nẵng", None], size=n, p=[0.4, 0.4, 0.15, 0.05]),
        "dest_province": rng.choice(["Hà Nội", "TP. Hồ Chí Minh", "Đà Nẵng", None], size=n, p=[0.3, 0.3, 0.2, 0.2]),
        "dest_prior_tx_90d": pd.array(rng.integers(0, 10, size=n), dtype="Int32"),
        "channel": channels,
        "os": oses,
        "browser": browsers,
        "device_id": devices,
        "device_known_days": pd.array([pd.NA if d is None else int(rng.integers(0, 200)) for d in devices], dtype="Int32"),
        "ip_country": rng.choice(["VN", "SG", "US", None], size=n, p=[0.85, 0.07, 0.05, 0.03]),
        "ip_distance_km": rng.uniform(0, 3000, size=n).round(1),
        "failed_attempts_24h": pd.array(rng.integers(0, 4, size=n), dtype="Int32"),
        "event_time_missing": pd.isna(event_times),
        "account_age_missing": np.zeros(n, dtype=bool),
        "dest_province_missing": np.zeros(n, dtype=bool),
        "device_missing": [d is None for d in devices],
        "ip_missing": np.zeros(n, dtype=bool),
        "failed_attempts_missing": np.zeros(n, dtype=bool),
        "isFraud": rng.integers(0, 2, size=n, dtype=np.int8),
    })
    df.loc[df["ip_country"].isna(), "ip_distance_km"] = np.nan
    df.loc[df["ip_country"].isna(), "ip_missing"] = True
    return df


def test_leakage_guard() -> None:
    df = _make_synthetic_batch(10)
    df_bad = df.assign(oldbalanceOrg=1000.0)
    tr = FraudFeatureTransformer()
    try:
        tr.fit(df_bad)
        raise AssertionError("Leakage guard failed to reject oldbalanceOrg")
    except ValueError:
        pass

    try:
        C.assert_no_leaky_columns(["log_amount", "is_cap_10m"])
        raise AssertionError("Leakage guard failed to reject is_cap_10m")
    except ValueError:
        pass
    print("[PASS] test_leakage_guard")


def test_batch_vs_online_history_parity() -> None:
    df = _make_synthetic_batch(250)
    # Shuffle input order to ensure batch sorting matches chronological replay
    df_shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    batch_hist = compute_historical_features(df_shuffled, aside_path=None)

    # Replay rows in exact same chronological order through OnlineFeatureStore
    from .split import chronological_order
    order = chronological_order(df_shuffled, aside_path=None)
    store = OnlineFeatureStore()
    online_rows = []
    for pos in order:
        rec = df_shuffled.iloc[pos].to_dict()
        online_rows.append(store.compute_for_record(rec, update=True))
    online_hist = pd.DataFrame(online_rows, index=df_shuffled.index[order]).reindex(df_shuffled.index)

    for col in C.HISTORY_COLUMNS:
        a = batch_hist[col].to_numpy(dtype=np.float64)
        b = online_hist[col].to_numpy(dtype=np.float64)
        both_nan = np.isnan(a) & np.isnan(b)
        close = np.isclose(a, b, rtol=1e-5, atol=1e-5, equal_nan=False)
        if not np.all(both_nan | close):
            diff = np.where(~(both_nan | close))[0][:5]
            raise AssertionError(
                f"Batch vs online mismatch in {col} at rows {diff}: batch={a[diff]}, online={b[diff]}"
            )
    print("[PASS] test_batch_vs_online_history_parity (exact match across all 12 history features)")


def test_single_transaction_parity_and_raw_normalization() -> None:
    df = _make_synthetic_batch(150)
    hist = compute_historical_features(df, aside_path=None)
    full = pd.concat([df, hist], axis=1)
    tc = full[full["type"].isin(C.FRAUD_TYPES)].reset_index(drop=True)

    # Test ALL 61 engineered features (including high_card_geo + missing_flags) to guarantee
    # zero output column-name collisions (e.g. dest_province_unknown vs dest_province_missing)
    # and zero forbidden characters for XGBoost.
    feats = list(ALL_ENGINEERED_FEATURES)
    for mode in ("linear", "rf", "gbdt"):
        pipe = build_feature_pipeline(feats, mode=mode, normalize_inputs=True)
        X_batch = pipe.fit_transform(tc)
        assert X_batch.columns.is_unique, f"Duplicate output columns in mode={mode}"
        assert not any(any(ch in str(c) for ch in "[]<>") for c in X_batch.columns), "XGBoost-unsafe column name"
        X_one = pipe.transform(tc.iloc[[0]])
        np.testing.assert_allclose(
            X_batch.iloc[0].to_numpy(dtype=np.float64),
            X_one.iloc[0].to_numpy(dtype=np.float64),
            rtol=1e-6,
            atol=1e-6,
            equal_nan=True,
        )

    # Test raw spelling / UTC normalization on a single transaction
    raw_rec = {
        "transaction_id": "TX9999999999",
        "event_time": "2026-09-15T19:30:00Z",  # -> 2026-09-16 02:30:00 UTC+7 (night!)
        "type": "transfer",
        "amount": 500000.0,
        "customer_id": "CUS0000001",
        "account_age_days": 10,
        "billing_country": "VN",
        "billing_province": "Binh Duong",      # pre-merger -> TP. Hồ Chí Minh
        "dest_province": "HCM",                # alias -> TP. Hồ Chí Minh (same province!)
        "dest_prior_tx_90d": 0,
        "channel": "mobile_app",
        "os": "Android OS",
        "browser": None,
        "device_id": "0123456789abcdef",
        "device_known_days": 0,
        "ip_country": "SG",
        "ip_distance_km": 1100.0,
        "failed_attempts_24h": 2,
    }
    tr = FraudFeatureTransformer(normalize_inputs=True)
    tr.fit(tc)
    out = tr.transform(pd.DataFrame([raw_rec]))
    assert out["event_hour"].iloc[0] == 2.0, f"Expected hour 2 after UTC+7, got {out['event_hour'].iloc[0]}"
    assert out["is_night"].iloc[0] == 1.0
    assert out["province_mismatch"].iloc[0] == 0.0, "Binh Duong merged into HCM -> mismatch should be 0"
    assert out["channel"].iloc[0] == "app"
    assert out["os"].iloc[0] == "Android"
    assert out["browser"].iloc[0] == "app_none"
    assert out["ip_foreign"].iloc[0] == 1.0
    print("[PASS] test_single_transaction_parity_and_raw_normalization")


def test_saved_models_if_present() -> None:
    models_dir = C.MODELS_DIR
    if not models_dir.exists():
        print("[SKIP] test_saved_models_if_present (models/ not generated yet)")
        return

    sample_tc = {
        "transaction_id": "TX9000000001",
        "event_time": "2026-09-24T19:15:00Z",  # UTC ISO string -> 2026-09-25 02:15:00 UTC+7
        "type": "TRANSFER",
        "amount": 250000.0,
        "customer_id": "CUS1234567",
        "account_age_days": 14,
        "billing_country": "VN",
        "billing_province": "Hà Nội",
        "dest_province": "TP. Hồ Chí Minh",
        "dest_prior_tx_90d": 0,
        "channel": "web",
        "os": "Windows",
        "browser": "Chrome",
        "device_id": "a1b2c3d4e5f60708",
        "device_known_days": 0,
        "ip_country": "SG",
        "ip_distance_km": 2200.0,
        "failed_attempts_24h": 2,
    }
    sample_payment = dict(sample_tc, type="PAYMENT")

    # Test standalone feature pipeline
    fp = models_dir / "feature_pipeline.joblib"
    if fp.exists():
        feat_pipe = joblib.load(fp)
        Xt = feat_pipe.transform(pd.DataFrame([sample_tc]))
        assert Xt.shape[0] == 1 and Xt.shape[1] > 0
        print(f"[PASS] saved feature pipeline {fp.name} ({fp.stat().st_size / 1024:.1f} KB, out_dim={Xt.shape[1]})")

    for p in sorted(models_dir.glob("*_pipeline.joblib")):
        if p.name == "feature_pipeline.joblib":
            continue
        size_mb = p.stat().st_size / (1024 * 1024)
        assert size_mb < 25.0, f"Model {p.name} too large for free-tier hosting: {size_mb:.2f} MB"
        scorer = FraudModelScorer.from_path(p)
        res_tc = scorer.score_transaction(sample_tc)
        res_pay = scorer.score_transaction(sample_payment)
        assert 0.0 <= res_tc["fraud_probability"] <= 1.0
        assert res_tc["in_fraud_scope"] is True
        assert res_pay["in_fraud_scope"] is False and res_pay["fraud_probability"] == 0.0
        print(
            f"[PASS] saved model {p.name} ({size_mb:.2f} MB): "
            f"p_tc={res_tc['fraud_probability']:.4f}, signals={res_tc['triggered_signals']}, "
            f"latency={res_tc['latency_ms']:.2f}ms"
        )


def main() -> None:
    test_leakage_guard()
    test_batch_vs_online_history_parity()
    test_single_transaction_parity_and_raw_normalization()
    test_saved_models_if_present()
    print("All feature & inference pipeline tests passed.")


if __name__ == "__main__":
    main()
