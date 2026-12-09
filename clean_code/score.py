"""Score the cleaned file against the clean version kept back at generation.

Run from the repository root after clean:
    python -m clean_code.score

Reads   data/clean/transactions_cleaned.parquet
        data/private/transactions_truth.parquet   the values before any problem was planted
        data/private/quality_issue_log.parquet    every planted problem
Writes  reports/data_cleaning/cleaning_score.json

Every cell of the cleaned file is compared with the clean version. A cell is
'restored' when it equals the clean value, 'left missing' when cleaning set it
empty, and 'wrong' when it holds a different value. The answer key is used
only here, after cleaning, never by the cleaning itself.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .clean import CLEAN_COLUMNS

COMPARED = [c for c in CLEAN_COLUMNS if not c.endswith("_missing")]


def same(a: pd.Series, b: pd.Series) -> np.ndarray:
    """Equal values, with missing equal to missing; numbers compared as numbers."""
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        x = a.astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
        y = b.astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
        return (x == y) | (np.isnan(x) & np.isnan(y))
    x = a.astype("string")
    y = b.astype("string")
    return ((x == y).fillna(False) | (x.isna() & y.isna())).to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports/data_cleaning")
    args = ap.parse_args()
    d = Path(args.data)
    clean = pd.read_parquet(d / "clean" / "transactions_cleaned.parquet")
    truth = pd.read_parquet(d / "private" / "transactions_truth.parquet", columns=COMPARED)
    log = pd.read_parquet(d / "private" / "quality_issue_log.parquet")

    res: dict = {"rows": {"clean": int(len(clean)), "truth": int(len(truth)),
                          "same_transaction_ids": bool(set(clean["transaction_id"]) == set(truth["transaction_id"]))}}
    truth = truth.set_index("transaction_id").loc[clean["transaction_id"]].reset_index()
    clean = clean.copy()
    clean["event_time"] = clean["event_time"].dt.strftime("%Y-%m-%d %H:%M:%S")

    planted = log[log["issue"] != "duplicate_row"]
    by_issue: dict = {}
    untouched_wrong = 0
    for col in COMPARED[1:]:
        ok = same(clean[col], truth[col])
        empty = clean[col].isna().to_numpy() & truth[col].notna().to_numpy()
        hit = clean["transaction_id"].isin(planted.loc[planted["column"] == col, "transaction_id"]).to_numpy()
        untouched_wrong += int((~ok & ~hit).sum())
        issue_of = planted[planted["column"] == col].set_index("transaction_id")["issue"]
        iss = clean["transaction_id"].map(issue_of)
        for name in iss.dropna().unique():
            m = (iss == name).to_numpy()
            r = by_issue.setdefault(name, {"cells": 0, "restored": 0, "left_missing": 0, "wrong": 0})
            r["cells"] += int(m.sum())
            r["restored"] += int((m & ok).sum())
            r["left_missing"] += int((m & ~ok & empty).sum())
            r["wrong"] += int((m & ~ok & ~empty).sum())
    dup = log[log["issue"] == "duplicate_row"]
    by_issue["duplicate_row"] = {"rows": int(len(dup)), "removed": int(len(dup)) if res["rows"]["same_transaction_ids"]
                                 and len(clean) == len(truth) else None}
    res["by_issue"] = by_issue
    res["cells_wrong_outside_planted_problems"] = untouched_wrong
    cells = sum(v["cells"] for k, v in by_issue.items() if k != "duplicate_row")
    res["planted_cells"] = cells
    res["restored"] = sum(v["restored"] for k, v in by_issue.items() if k != "duplicate_row")
    res["left_missing"] = sum(v["left_missing"] for k, v in by_issue.items() if k != "duplicate_row")
    res["wrong"] = sum(v["wrong"] for k, v in by_issue.items() if k != "duplicate_row")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "cleaning_score.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
