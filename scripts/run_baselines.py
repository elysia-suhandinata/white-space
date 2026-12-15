"""Score four baselines that use clicks only (no article text) on validation.

Run scripts/build_dataset.py first, then:
    uv run scripts/run_baselines.py
"""

import functools
import sys

import numpy as np
import pandas as pd

from build_dataset import PROCESSED_DIR, PROJECT_ROOT

# Let Python find the code in src/. (Installing the project as a package
# fails on this Mac: iCloud marks .venv files hidden, and Python skips them.)
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from white_space.evaluate import K, evaluate  # noqa: E402

RESULTS_PATH = PROJECT_ROOT / "results" / "baselines.csv"


def popularity_baseline(train: pd.DataFrame):
    """Recommend the most-clicked targets in train, the same list for everyone."""
    clicks_in = train.groupby("curr")["n"].sum()
    # Sort by title first so ties are always broken the same way.
    ranked = clicks_in.sort_index().sort_values(ascending=False, kind="stable")
    # One extra, in case the source itself is among the top 10.
    top = ranked.index[: K + 1].tolist()

    def recommend(source: str) -> list[str]:
        return [title for title in top if title != source][:K]

    return recommend


def reverse_clicks_baseline(train: pd.DataFrame):
    """For source A, recommend the articles whose readers most often click to A."""
    ordered = train.sort_values(["curr", "n", "prev"], ascending=[True, False, True])
    top = ordered.groupby("curr").head(K + 1)
    clicked_from = top.groupby("curr")["prev"].agg(list).to_dict()

    def recommend(source: str) -> list[str]:
        return [title for title in clicked_from.get(source, []) if title != source][:K]

    return recommend


def co_target_baseline(train: pd.DataFrame, weighted: bool = False):
    """For source A, find the articles B that click to A, then recommend the
    articles C those B's send readers to, scored by the sum of share(B -> C).

    With weighted=True, each B counts in proportion to share(B -> A), so a B
    that sends much of its traffic to A has more say than one that rarely does.
    """
    prev = train["prev"].to_numpy()
    curr = train["curr"].to_numpy()
    share = train["share"].to_numpy()
    rows_into = train.groupby("curr").indices  # A -> rows B -> A
    rows_out_of = train.groupby("prev").indices  # B -> rows B -> C

    @functools.cache  # each source is asked for more than once
    def recommend(source: str) -> list[str]:
        rows_in = rows_into.get(source, [])
        if len(rows_in) == 0:
            return []
        out_rows = [rows_out_of[b] for b in prev[rows_in]]
        rows = np.concatenate(out_rows)
        weights = share[rows]
        if weighted:
            # Repeat each B's share(B -> A) once for every C that B links to.
            sizes = [len(r) for r in out_rows]
            weights = weights * np.repeat(share[rows_in], sizes)
        titles, which = np.unique(curr[rows], return_inverse=True)
        scores = np.bincount(which, weights=weights)
        # Best score first; ties broken alphabetically (titles are sorted).
        order = np.argsort(-scores, kind="stable")
        return [titles[i] for i in order if titles[i] != source][:K]

    return recommend


def main() -> None:
    splits = {
        name: pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")
        for name in ("train", "validation", "test")
    }
    train, validation = splits["train"], splits["validation"]
    # The full article set: every title in any split.
    articles = sorted(
        pd.concat([s[col] for s in splits.values() for col in ("prev", "curr")])
        .unique()
        .tolist()
    )
    print(f"Articles: {len(articles):,}. Validation sources: "
          f"{validation['prev'].nunique():,}")

    baselines = {
        "popularity": popularity_baseline(train),
        "reverse_clicks": reverse_clicks_baseline(train),
        "co_target": co_target_baseline(train),
        "co_target_weighted": co_target_baseline(train, weighted=True),
    }

    tables = []
    for name, recommend in baselines.items():
        lengths = pd.Series([len(recommend(s)) for s in validation["prev"].unique()])
        print(f"{name}: {(lengths < K).mean():.1%} of sources get fewer than {K} "
              f"recommendations, {(lengths == 0).mean():.1%} get none")
        table = evaluate(recommend, validation, train, articles)
        tables.append(table.assign(baseline=name))

    results = pd.concat(tables, ignore_index=True)
    results = results[["baseline"] + [c for c in results.columns if c != "baseline"]]

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)

    print()
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
