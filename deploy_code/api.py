"""FastAPI application. Run from the repository root:

    uvicorn deploy_code.api:app --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse

from . import config as D
from .schemas import Batch, Score, Transaction
from .service import FraudService

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = FraudService()
    # The first prediction loads lazy parts of the libraries. Pay for it here, not on a user request.
    app.state.service.score({"type": "TRANSFER", "amount": 1.0}, remember=False)
    yield


app = FastAPI(
    title="E-commerce payment fraud scoring",
    version="1.0.0",
    description="Scores one payment in real time and returns a risk score with a decision band: "
                "auto_approve, manual_review or auto_block.",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")


@app.get("/health")
def health() -> dict:
    service = app.state.service
    return {"status": "ok", "model": service.policy["candidate"],
            "model_sha256": service.manifest["sha256"]["pipeline.joblib"]}


@app.get("/policy")
def policy() -> dict:
    """Thresholds, cost assumptions and the scope they apply to."""
    return app.state.service.policy


@app.post("/score")
def score(transaction: Transaction) -> Score:
    return app.state.service.score(transaction.model_dump())


@app.post("/score/batch")
def score_batch(batch: Batch) -> list[Score]:
    """Scores in the order given, so earlier rows count as history for later ones."""
    return app.state.service.score_many([t.model_dump() for t in batch.transactions])


@app.get("/monitoring/live")
def live() -> dict:
    """Drift of the transactions scored since the last restart against the training data."""
    return app.state.service.live_drift()


@app.get("/demo/transactions")
def demo_transactions() -> list[dict]:
    """Held-out payments used by the review-queue demo."""
    if not D.DEMO_PATH.exists():
        raise HTTPException(404, "No demo transactions in this bundle")
    return json.loads(D.DEMO_PATH.read_text(encoding="utf-8"))
