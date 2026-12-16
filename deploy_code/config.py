"""Paths and limits shared by the API, the demo and the bundle builder."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The bundle is committed, so a free-tier host needs neither the dataset nor a training run.
BUNDLE = ROOT / "deploy_code" / "bundle"
PIPELINE_PATH = BUNDLE / "pipeline.joblib"
POLICY_PATH = BUNDLE / "policy.json"
MANIFEST_PATH = BUNDLE / "manifest.json"
DEMO_PATH = BUNDLE / "demo_transactions.json"
REFERENCE_PATH = BUNDLE / "drift_reference.json"

MAX_BATCH = 200          # transactions per /score/batch call
MIN_LIVE = 200           # fewer scored transactions than this: PSI is mostly sampling noise
LIVE_WINDOW = 5_000      # latest scored transactions kept in memory for /monitoring/live
MAX_HISTORY = 100_000    # transactions remembered for device sharing before a reset (free-tier RAM)
