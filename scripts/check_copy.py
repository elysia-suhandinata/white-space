"""Check that numbers hard-coded in the Model Lab copy still match the
measured values in results/test_*.csv.

The Model Lab page used to abort its render when the two diverged; that
replaced the page with an error for every visitor the moment the CSVs
moved. This script does the same comparison on demand, prints every
mismatch and exits non-zero so it can be wired into a pre-commit or CI
check.

What is checked:
    - "+32%" Recall@10 improvement (test, not_reverse_in_train)
    - "+25%" NDCG@10 improvement  (test, not_reverse_in_train)
    - "35.3% / 14.5% / 7.0%" shared / discovery / text-match hit rates
      (test_disagreement.csv, not_reverse_in_train)

Each expected value is compared under the same rounding rule used in the
copy: whole percent for the improvements (via builtin round()),
one-decimal percent for the hit rates. Tolerance covers only off-by-one
in the last displayed digit — if the measured value crosses into the
next rounding bucket, the check fails and the copy must be updated.

Usage:
    uv run scripts/check_copy.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
BASELINES = RESULTS_DIR / "test_baselines.csv"
FINETUNED = RESULTS_DIR / "test_finetuned.csv"
DISAGREEMENT = RESULTS_DIR / "test_disagreement.csv"


def _row(df: pd.DataFrame, **where: str) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for col, val in where.items():
        mask &= df[col] == val
    matches = df[mask]
    if matches.empty:
        raise LookupError(f"no row matched {where}")
    if len(matches) > 1:
        raise LookupError(f"{len(matches)} rows matched {where}; expected one")
    return matches.iloc[0]


def check() -> list[str]:
    """Return a list of human-readable mismatch messages, empty if all match."""
    baselines = pd.read_csv(BASELINES)
    finetuned = pd.read_csv(FINETUNED)
    disagreement = pd.read_csv(DISAGREEMENT)

    bge = _row(baselines, baseline="BAAI/bge-small-en-v1.5", group="not_reverse_in_train")
    fin = _row(finetuned, baseline="bge_small_finetuned", group="not_reverse_in_train")
    both = _row(disagreement, label="both", group="not_reverse_in_train")
    beh  = _row(disagreement, label="behavioral_only", group="not_reverse_in_train")
    sem  = _row(disagreement, label="semantic_only", group="not_reverse_in_train")

    recall_imp = (fin["recall_at_10"] - bge["recall_at_10"]) / bge["recall_at_10"] * 100
    ndcg_imp   = (fin["ndcg_at_10"]   - bge["ndcg_at_10"])   / bge["ndcg_at_10"]   * 100

    claims = [
        # label,                 copy says,  measured,                    display rule
        ("Recall@10 improvement", 32,        round(recall_imp),           "whole %"),
        ("NDCG@10 improvement",   25,        round(ndcg_imp),             "whole %"),
        ("Shared hit rate",       35.3,      round(both["fraction_real"] * 1000) / 10, "one-decimal %"),
        ("Discovery hit rate",    14.5,      round(beh["fraction_real"]  * 1000) / 10, "one-decimal %"),
        ("Text match hit rate",    7.0,      round(sem["fraction_real"]  * 1000) / 10, "one-decimal %"),
    ]

    mismatches: list[str] = []
    for label, copy_val, measured, rule in claims:
        if copy_val != measured:
            mismatches.append(
                f"{label}: copy says {copy_val}, measured {measured} ({rule})"
            )
    return mismatches


def main() -> int:
    for p in (BASELINES, FINETUNED, DISAGREEMENT):
        if not p.exists():
            print(f"missing {p.relative_to(PROJECT_ROOT)}", file=sys.stderr)
            return 2
    mismatches = check()
    if not mismatches:
        print("Model Lab copy matches results/test_*.csv.")
        return 0
    print("Model Lab copy mismatches:")
    for m in mismatches:
        print(f"  - {m}")
    print("Update the copy in web/app.js or the CSVs.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
