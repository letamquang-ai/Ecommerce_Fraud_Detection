"""Load the final model with its paired thresholds and score transactions."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
from threading import Lock
import time

import numpy as np
import pandas as pd

from model_code import config as C
from model_code.history import OnlineFeatureStore
from model_code.inference import FraudModelScorer, extract_triggered_signals
from monitor_code.drift import psi
from monitor_code.triggers import Rules

from . import config as D

DEVICE_HISTORY = ("device_customers_so_far", "device_is_shared")
IDENTIFIERS = C.IDENTIFIER_AND_TARGET_COLUMNS - {"event_time"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vietnam_time(value: str) -> str:
    """One spelling for every row: pandas reads a column with the format of its first value."""
    moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if moment.tzinfo is not None:
        moment = moment.replace(tzinfo=None) + timedelta(hours=7)
    return moment.strftime("%Y-%m-%d %H:%M:%S")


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
        return self.score_many([transaction], remember)[0]

    def score_many(self, transactions: list[dict], remember: bool = True) -> list[dict]:
        """Score in the order given. The model runs once for all rows, which a small host needs.

        Gives the same answers as FraudModelScorer.score_transaction on each row (tested).
        """
        started = time.perf_counter()
        records, histories, sources = [], [], []
        for transaction in transactions:
            record = {k: v for k, v in transaction.items() if v is not None and v != ""}
            if "event_time" in record:
                record["event_time"] = vietnam_time(record["event_time"])
            history, source = self._history(record)
            records.append(record)
            histories.append(history)
            sources.append(source)
        frame = pd.DataFrame([{**r, **h} for r, h in zip(records, histories)])
        steps = self.scorer.pipeline
        signals = steps.named_steps["engineer"].transform(frame)
        in_scope = frame["type"].isin(C.FRAUD_TYPES).to_numpy()
        scores = np.zeros(len(frame))
        if in_scope.any():
            scores[in_scope] = steps[1:].predict_proba(signals[in_scope])[:, 1]
        cuts = self.policy["thresholds"]
        bands = np.select([scores >= cuts["block"], scores >= cuts["review"]],
                          ["auto_block", "manual_review"], "auto_approve")
        latency = round((time.perf_counter() - started) * 1000 / len(frame), 3)
        answers = [{
            "transaction_id": record.get("transaction_id"),
            "transaction_type": record["type"],
            "risk_score": round(float(scores[i]), 6),
            "decision_band": str(bands[i]),
            "in_fraud_scope": bool(in_scope[i]),
            "triggered_signals": extract_triggered_signals(signals.iloc[i]),
            "device_history": sources[i],
            "model": self.policy["candidate"],
            "latency_ms": latency,
            "note": None if in_scope[i] else f"{record['type']} has no fraud in the training data, so it scores 0.",
        } for i, record in enumerate(records)]
        if remember:
            with self._lock:
                for record, history, answer in zip(records, histories, answers):
                    if answer["in_fraud_scope"]:
                        kept = {k: v for k, v in record.items() if k not in IDENTIFIERS}
                        kept.update(device_customers_so_far=history["device_customers_so_far"],
                                    risk_score=answer["risk_score"], decision_band=answer["decision_band"])
                        self.recent.append(kept)
        return answers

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
