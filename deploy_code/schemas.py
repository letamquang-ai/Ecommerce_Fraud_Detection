"""Request and response contracts of the scoring API."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Band = Literal["auto_approve", "manual_review", "auto_block"]


class Transaction(BaseModel):
    """One incoming payment. Only type and amount are required; a missing field is scored as missing.

    Unknown fields are rejected, so PaySim balances or a label can never reach the model.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={"example": {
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
        }},
    )

    type: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
    amount: float = Field(ge=0, allow_inf_nan=False, description="Source currency unit of PaySim")
    transaction_id: str | None = Field(None, max_length=64)
    event_time: str | None = Field(None, max_length=40, description="Vietnam time, or UTC when it ends in Z")
    customer_id: str | None = Field(None, max_length=64)
    account_age_days: int | None = Field(None, ge=0, le=36_500)
    billing_country: str | None = Field(None, max_length=2)
    billing_province: str | None = Field(None, max_length=64)
    dest_province: str | None = Field(None, max_length=64)
    dest_prior_tx_90d: int | None = Field(None, ge=0)
    channel: str | None = Field(None, max_length=32)
    os: str | None = Field(None, max_length=32)
    browser: str | None = Field(None, max_length=32)
    device_id: str | None = Field(None, max_length=64)
    device_known_days: int | None = Field(None, ge=0, le=36_500)
    ip_country: str | None = Field(None, max_length=2)
    ip_distance_km: float | None = Field(None, ge=0, le=21_000, allow_inf_nan=False)
    failed_attempts_24h: int | None = Field(None, ge=0)
    device_customers_so_far: int | None = Field(
        None, ge=1,
        description="Distinct customers seen on this device, this one included. "
                    "When omitted, the API counts them from the traffic it has scored since it started.")

    @field_validator("type", mode="before")
    @classmethod
    def upper_type(cls, value):
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("event_time")
    @classmethod
    def readable_time(cls, value):
        if value is not None:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is not None and not value.endswith("Z"):
                raise ValueError("use Vietnam local time without an offset, or UTC ending in Z")
        return value


class Score(BaseModel):
    transaction_id: str | None
    transaction_type: str
    risk_score: float = Field(description="Ranks risk between 0 and 1. It is not a fraud probability.")
    decision_band: Band
    in_fraud_scope: bool
    triggered_signals: list[str]
    device_history: Literal["request", "memory", "none"]
    model: str
    latency_ms: float
    note: str | None


class Batch(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=200)
