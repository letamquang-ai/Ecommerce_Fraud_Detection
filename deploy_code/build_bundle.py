"""Collect everything the live services need into deploy_code/bundle/ (committed, under 2 MB).

    python -m deploy_code.build_bundle

Needs models/evaluation/ from `python -m eval_code.experiment` and the history cache.
"""
from __future__ import annotations

import json
import platform
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from model_code import config as C
from model_code.select import FEATURE_CACHE_PATH
from monitor_code.data import load_scored
from monitor_code.drift import fit_reference

from . import config as D
from .schemas import Transaction
from .service import sha256

MODEL = Path("models/evaluation")
# The demo needs work for the analyst, so flagged payments are far more common than in real traffic.
DEMO_ROWS = {"auto_approve": 60, "manual_review": 45, "auto_block": 15}


def demo_transactions(pipeline, cuts: dict) -> list[dict]:
    """Sample held-out payments per band and write them as API requests."""
    test = pd.read_parquet(FEATURE_CACHE_PATH, filters=[("split", "=", "test")]).reset_index(drop=True)
    test = test[test.event_time.notna()]
    score = pipeline.predict_proba(test)[:, 1]
    band = np.select([score >= cuts["block"], score >= cuts["review"]],
                     ["auto_block", "manual_review"], "auto_approve")
    picked = pd.concat([test[band == name].sample(n, random_state=C.SEED) for name, n in DEMO_ROWS.items()])
    picked = picked.sort_values("event_time")
    fields = [f for f in Transaction.model_fields if f in picked.columns]
    rows = []
    for record in picked.to_dict("records"):
        transaction = {f: record[f] for f in fields if pd.notna(record[f])}
        transaction["event_time"] = str(record["event_time"])
        # Round-trip through the request schema: integers stay integers and ranges are checked.
        valid = Transaction(**transaction).model_dump(exclude_none=True)
        rows.append({"transaction": valid, "confirmed_fraud": bool(record["isFraud"])})
    return rows


def main() -> None:
    D.BUNDLE.mkdir(parents=True, exist_ok=True)
    for path in (D.PIPELINE_PATH, D.POLICY_PATH):
        shutil.copyfile(MODEL / path.name, path)
    pipeline = joblib.load(D.PIPELINE_PATH)
    cuts = json.loads(D.POLICY_PATH.read_text(encoding="utf-8"))["thresholds"]

    _, train = load_scored("train", pipeline)
    D.REFERENCE_PATH.write_text(json.dumps(fit_reference(train), indent=1, ensure_ascii=False), encoding="utf-8")
    D.DEMO_PATH.write_text(json.dumps(demo_transactions(pipeline, cuts), indent=1, ensure_ascii=False),
                           encoding="utf-8")
    manifest = {
        "sha256": {p.name: sha256(p) for p in (D.PIPELINE_PATH, D.POLICY_PATH)},
        "python": platform.python_version(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "joblib": joblib.__version__},
    }
    D.MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for path in sorted(D.BUNDLE.iterdir()):
        print(f"{path.name:26} {path.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()
