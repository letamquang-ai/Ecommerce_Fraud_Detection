"""Evidently drift report: the last 7 replayed days against the training data.

Evidently 0.7 does not import under the project's pandas 3, so it runs in its own environment
and only reads the two samples written by `python -m monitor_code.run`:

    .venvs/evidently/bin/python monitor_code/evidently_report.py
"""
from pathlib import Path

from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
import pandas as pd

SAMPLES = Path("data/monitoring")
OUT = Path("reports/monitoring/evidently_drift_report.html")
CATEGORICAL = ["type", "channel", "os", "browser"]


def main() -> None:
    frames = {n: pd.read_parquet(SAMPLES / f"{n}.parquet") for n in ("reference", "current")}
    numeric = [c for c in frames["reference"].columns if c not in CATEGORICAL]
    definition = DataDefinition(numerical_columns=numeric, categorical_columns=CATEGORICAL)
    data = {n: Dataset.from_pandas(f, data_definition=definition) for n, f in frames.items()}
    # Same measure and limit as the retraining triggers, so the two reports can be compared.
    report = Report([DataDriftPreset(method="psi", threshold=0.25)])
    report.run(current_data=data["current"], reference_data=data["reference"]).save_html(str(OUT))
    print(f"{OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
