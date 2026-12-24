"""Export the Model Lab's CSV tables to a single JSON payload.

The local backend's /api/results endpoint reads results/*.csv at
runtime and returns { hit_rates, csvs: [{name, columns, rows}], figures }.
The static Lab reads the same shape under site/data/lab.json and renders
the same editorial page. Only CSVs the Lab actually consumes are
included:

    test_baselines.csv, test_finetuned.csv   model-performance table
    test_disagreement.csv                    overlap strip (35.3 / 14.5 / 7.0)
    test_slider.csv                          relevance/novelty chart
    train_loss.csv                           training loss chart

The Lab draws every chart natively from these CSVs, so `figures` stays
empty. `hit_rates` from the validation split is omitted because
`extractLabNumbers` (the only consumer of the payload) reads only the
test-split CSV rows above.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
SITE_DATA_DIR = PROJECT_ROOT / "site" / "data"

LAB_CSVS = [
    "test_baselines.csv",
    "test_finetuned.csv",
    "test_disagreement.csv",
    "test_slider.csv",
    "train_loss.csv",
]


def _clean(v):
    """pandas gives us numpy floats that pass through json but NaN/inf
    don't: encode them as null so JSON.parse doesn't choke."""
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _rows(df: pd.DataFrame) -> list[dict]:
    out = []
    for rec in df.to_dict(orient="records"):
        out.append({k: _clean(v) for k, v in rec.items()})
    return out


def main() -> None:
    SITE_DATA_DIR.mkdir(parents=True, exist_ok=True)

    csvs = []
    for name in LAB_CSVS:
        path = RESULTS_DIR / name
        if not path.exists():
            raise SystemExit(f"Missing {path.relative_to(PROJECT_ROOT)}")
        df = pd.read_csv(path)
        csvs.append({
            "name": name,
            "columns": df.columns.tolist(),
            "rows": _rows(df),
        })
        print(f"  {name}: {len(df)} rows, {len(df.columns)} columns")

    payload = {"csvs": csvs, "figures": []}
    out = SITE_DATA_DIR / "lab.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    size = out.stat().st_size
    print(f"\nWrote {out.relative_to(PROJECT_ROOT)} ({size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
