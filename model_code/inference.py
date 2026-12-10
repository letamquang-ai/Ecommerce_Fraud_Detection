"""Real-time single-transaction inference interface for Task 5 API deployment.

Usage:
    from model_code.inference import FraudModelScorer

    scorer = FraudModelScorer.from_path("models/lightgbm_pipeline.joblib")
    result = scorer.score_transaction({
        "transaction_id": "TX9000000001",
        "event_time": "2026-09-25 02:15:00",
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
    })
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from . import config as C
from .history import OnlineFeatureStore

ALLOWED_API_FIELDS = set(C.CLEAN_INPUT_COLUMNS) | set(C.HISTORY_COLUMNS) | {"event_hour"}


def extract_triggered_signals(engineered_row: pd.Series) -> list[str]:
    """Return human-readable risk signals active on an engineered transaction row."""
    checks = [
        ("new_device", "is_new_device"),
        ("first_time_payee", "is_new_payee"),
        ("night_hour_00_05", "is_night"),
        ("failed_attempts_24h", "has_failed_attempts"),
        ("young_account_lt_30d", "is_young_account"),
        ("foreign_ip", "ip_foreign"),
        ("shared_device", "device_is_shared"),
        ("province_mismatch", "province_mismatch"),
        ("ip_distance_gt_500km", "ip_dist_gt_500km"),
        ("web_session", "is_web"),
    ]
    active = []
    for label, col in checks:
        if col in engineered_row.index:
            val = engineered_row[col]
            if pd.notna(val) and float(val) >= 1.0:
                active.append(label)
    return active


class FraudModelScorer:
    """Wrapper around a saved sklearn Pipeline for real-time single-transaction scoring."""

    def __init__(
        self,
        pipeline: Pipeline,
        feature_store: OnlineFeatureStore | None = None,
        model_name: str = "unknown",
    ) -> None:
        self.pipeline = pipeline
        self.feature_store = feature_store if feature_store is not None else OnlineFeatureStore()
        self.model_name = model_name

    @classmethod
    def from_path(
        cls,
        model_path: str | Path,
        feature_store: OnlineFeatureStore | None = None,
    ) -> "FraudModelScorer":
        path = Path(model_path)
        pipeline = joblib.load(path)
        # Ensure API input normalization is enabled on the engineer step
        if "engineer" in pipeline.named_steps:
            pipeline.named_steps["engineer"].normalize_inputs = True
        return cls(pipeline=pipeline, feature_store=feature_store, model_name=path.stem)

    def _prepare_frame(
        self,
        record: dict[str, Any],
        update_store: bool = False,
        precomputed_history: dict[str, float] | None = None,
    ) -> tuple[pd.DataFrame, str]:
        # Strip any forbidden/extra columns so an API payload can never leak forbidden fields
        clean_rec = {k: v for k, v in record.items() if k in ALLOWED_API_FIELDS}

        if precomputed_history is not None:
            hist = dict(precomputed_history)
        elif any(col in clean_rec for col in C.HISTORY_COLUMNS):
            # Caller already supplied historical features (e.g. from external Redis/Feast)
            hist = {col: clean_rec.get(col, np.nan) for col in C.HISTORY_COLUMNS}
        else:
            hist = self.feature_store.compute_for_record(record, update=update_store)

        merged = {**clean_rec, **hist}
        tx_type = str(merged.get("type", "")).upper().strip()
        return pd.DataFrame([merged]), tx_type

    def score_transaction(
        self,
        record: dict[str, Any],
        update_store: bool = False,
        precomputed_history: dict[str, float] | None = None,
        thresholds: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Score a single incoming transaction in real time.

        Parameters
        ----------
        record : dict
            Single transaction payload (cleaned or raw spellings accepted).
        update_store : bool, default=False
            Whether to append this transaction to the in-memory `OnlineFeatureStore`.
        precomputed_history : dict | None
            Optional externally computed historical features (from Redis/Feast).
        thresholds : dict | None
            Optional Task 4 decision thresholds, e.g. `{"review": 0.05, "block": 0.25}`.
        """
        t0 = time.perf_counter()
        df_one, tx_type = self._prepare_frame(
            record,
            update_store=update_store,
            precomputed_history=precomputed_history,
        )

        in_scope = tx_type in C.FRAUD_TYPES
        if "engineer" in self.pipeline.named_steps:
            eng_df = self.pipeline.named_steps["engineer"].transform(df_one)
            triggered = extract_triggered_signals(eng_df.iloc[0])
        else:
            triggered = []

        if in_scope:
            prob = float(self.pipeline.predict_proba(df_one)[0, 1])
            note = None
        else:
            prob = 0.0
            note = (
                f"Transaction type '{tx_type}' has zero historical fraud labels in the "
                "training dataset; gated to 0.0 per dataset scope."
            )

        decision_band = None
        if thresholds is not None:
            t_review = float(thresholds["review"])
            t_block = float(thresholds["block"])
            if prob >= t_block:
                decision_band = "auto_block"
            elif prob >= t_review:
                decision_band = "manual_review"
            else:
                decision_band = "auto_approve"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "transaction_id": record.get("transaction_id"),
            "model_name": self.model_name,
            "transaction_type": tx_type,
            "in_fraud_scope": in_scope,
            "fraud_probability": round(prob, 6),
            "decision_band": decision_band,
            "triggered_signals": triggered,
            "latency_ms": latency_ms,
            "note": note,
        }


def score_single_transaction(
    model_path: str | Path,
    record: dict[str, Any],
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Convenience one-liner for scoring a single transaction from a saved model path."""
    scorer = FraudModelScorer.from_path(model_path)
    return scorer.score_transaction(record, thresholds=thresholds)
