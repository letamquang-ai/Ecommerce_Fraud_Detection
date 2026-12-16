"""Load the final model with its paired thresholds and score transactions."""
from __future__ import annotations

from collections import deque
import hashlib
import json
from pathlib import Path
from threading import Lock

import pandas as pd

from model_code import config as C
from model_code.history import OnlineFeatureStore
from model_code.inference import FraudModelScorer
from monitor_code.drift import psi
from monitor_code.triggers import Rules

from . import config as D

DEVICE_HISTORY = ("device_customers_so_far", "device_is_shared")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FraudService:
    """Thread-safe scorer. Device sharing is the only history the selected model reads."""

    def __init__(self, bundle: Path = D.BUNDLE) -> None:
        self.manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        # Thresholds only mean something for the model they were chosen on.
        for name, digest in self.manifest["sha256"].items():
            if sha256(bundle / name) != digest:
                raise RuntimeError(f"{name} does not match manifest.json. Rebuild the bundle.")
        self.policy = json.loads((bundle / "policy.json").read_text(encoding="utf-8"))
        self.reference = json.loads((bundle / "drift_reference.json").read_text(encoding="utf-8"))
        self.scorer = FraudModelScorer.from_path(bundle / "pipeline.joblib")
        used = set(self.scorer.pipeline.named_steps["engineer"].feature_names_out_)
        unsupported = (used & set(C.HISTORY_COLUMNS)) - set(DEVICE_HISTORY)
        if unsupported:
            raise RuntimeError(f"The model needs history the API does not keep: {sorted(unsupported)}")
        self.recent: deque[dict] = deque(maxlen=D.LIVE_WINDOW)
        self._lock = Lock()
        self._seen = 0

    def _history(self, record: dict) -> tuple[dict, str]:
        supplied = record.pop("device_customers_so_far", None)
        with self._lock:
            if self._seen >= D.MAX_HISTORY:
                self.scorer.feature_store = OnlineFeatureStore()
                self._seen = 0
            self._seen += 1
            history = self.scorer.feature_store.compute_for_record(record, update=True)
        if supplied is not None:
            history["device_customers_so_far"] = float(supplied)
            history["device_is_shared"] = float(supplied >= 2)
            return history, "request"
        return history, "memory" if record.get("device_id") else "none"

    def score(self, transaction: dict, remember: bool = True) -> dict:
        record = {k: v for k, v in transaction.items() if v is not None and v != ""}
        history, source = self._history(record)
        result = self.scorer.score_transaction(
            record, precomputed_history=history, thresholds=self.policy["thresholds"])
        answer = {
            "transaction_id": result["transaction_id"],
            "transaction_type": result["transaction_type"],
            "risk_score": result["fraud_probability"],
            "decision_band": result["decision_band"],
            "in_fraud_scope": result["in_fraud_scope"],
            "triggered_signals": result["triggered_signals"],
            "device_history": source,
            "model": self.policy["candidate"],
            "latency_ms": result["latency_ms"],
            "note": result["note"],
        }
        if remember and result["in_fraud_scope"]:
            kept = {k: v for k, v in record.items() if k not in C.IDENTIFIER_AND_TARGET_COLUMNS - {"event_time"}}
            kept.update(device_customers_so_far=history["device_customers_so_far"],
                        risk_score=answer["risk_score"], decision_band=answer["decision_band"])
            with self._lock:
                self.recent.append(kept)
        return answer

    def live_drift(self) -> dict:
        """PSI of the latest scored transfers and cash-outs against the training data."""
        with self._lock:
            rows = list(self.recent)
        if len(rows) < D.MIN_LIVE:
            return {"status": "collecting", "transactions": len(rows), "needed": D.MIN_LIVE}
        frame = pd.DataFrame(rows)
        signals = self.scorer.pipeline.named_steps["engineer"].transform(
            frame.drop(columns=["risk_score", "decision_band"]))
        values = psi(self.reference, signals.assign(risk_score=frame.risk_score))
        inputs, rules = values.drop("risk_score"), Rules()
        shifted = inputs[inputs >= rules.psi_limit].sort_values(ascending=False)
        drifted = values["risk_score"] >= rules.psi_limit or len(shifted) >= rules.max_shifted_inputs
        return {
            "status": "drift" if drifted else "ok",
            "transactions": len(frame),
            "score_psi": round(values["risk_score"], 4),
            "shifted_inputs": shifted.round(4).to_dict(),
            "input_psi": inputs.round(4).to_dict(),
            "band_share": frame.decision_band.value_counts(normalize=True).round(4).to_dict(),
        }
