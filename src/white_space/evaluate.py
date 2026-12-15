"""Score a recommender against the real clicks in a validation or test split.

A recommender is any function that takes a source article title and returns
its top 10 target titles, best first.

Every metric is reported for three groups of pairs. A pair A -> B, whether a
real click or a recommendation, is "reverse in train" when train contains the
opposite click, B -> A:
    all                   every pair
    reverse_in_train      only pairs whose reverse is in train
    not_reverse_in_train  only pairs whose reverse is not in train
"""

import math
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

K = 10
Recommender = Callable[[str], list[str]]

GROUPS = {
    "all": lambda is_reverse: True,
    "reverse_in_train": lambda is_reverse: is_reverse,
    "not_reverse_in_train": lambda is_reverse: not is_reverse,
}


def surprise_scores(train: pd.DataFrame, articles: list[str]) -> pd.Series:
    """Return -log2(popularity) for every article, where popularity is its
    fraction of all incoming clicks in train.

    One click is added to every article first, so an article nobody clicked
    into gets a large but finite score instead of infinity.
    """
    clicks_in = train.groupby("curr")["n"].sum().reindex(articles, fill_value=0)
    popularity = (clicks_in + 1) / (clicks_in.sum() + len(articles))
    return -np.log2(popularity)


def check_recommendations(source: str, recs: list[str], articles: set[str]) -> None:
    """Stop if a recommender breaks the rules, instead of quietly fixing it."""
    if len(recs) > K:
        raise ValueError(f"{source}: {len(recs)} recommendations, more than {K}")
    if len(set(recs)) != len(recs):
        raise ValueError(f"{source}: the same article is recommended twice")
    if source in recs:
        raise ValueError(f"{source}: the source recommends itself")
    unknown = [rec for rec in recs if rec not in articles]
    if unknown:
        raise ValueError(f"{source}: unknown articles {unknown[:3]}")


def dcg(gains: Iterable[float]) -> float:
    """Discounted cumulative gain: later positions count for less."""
    return sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))


def evaluate(
    recommend: Recommender,
    split: pd.DataFrame,
    train: pd.DataFrame,
    articles: list[str],
) -> pd.DataFrame:
    """Return one row per group with Recall@10, NDCG@10, novelty and coverage.

    split is the validation or test table; articles is the full article set.
    """
    article_set = set(articles)
    surprise = surprise_scores(train, articles)
    train_pairs = set(zip(train["prev"], train["curr"]))

    # Our own reverse check must agree with the column saved in the split.
    reverse = [(b, a) in train_pairs for a, b in zip(split["prev"], split["curr"])]
    assert reverse == split["reverse_in_train"].tolist(), "reverse_in_train mismatch"

    scores = {group: [] for group in GROUPS}  # (recall, ndcg) per source
    recommended = {group: [] for group in GROUPS}  # every recommended title

    for source, targets in split.groupby("prev", sort=True):
        recs = recommend(source)
        check_recommendations(source, recs, article_set)
        recs_reverse = [(rec, source) in train_pairs for rec in recs]

        for group, keep in GROUPS.items():
            recommended[group] += [
                rec for rec, is_rev in zip(recs, recs_reverse) if keep(is_rev)
            ]
            relevant = {
                target: share
                for target, share, is_rev in zip(
                    targets["curr"], targets["share"], targets["reverse_in_train"]
                )
                if keep(is_rev)
            }
            # A source with no real clicks in this group cannot be scored here.
            if not relevant:
                continue
            hits = sum(rec in relevant for rec in recs)
            recall = hits / len(relevant)
            ideal = dcg(sorted(relevant.values(), reverse=True)[:K])
            ndcg = dcg(relevant.get(rec, 0.0) for rec in recs) / ideal
            scores[group].append((recall, ndcg))

    rows = []
    for group in GROUPS:
        per_source = np.array(scores[group]).reshape(-1, 2)
        titles = recommended[group]
        rows.append(
            {
                "group": group,
                "sources": len(per_source),
                "recall_at_10": per_source[:, 0].mean(),
                "ndcg_at_10": per_source[:, 1].mean(),
                "novelty": surprise[titles].mean() if titles else float("nan"),
                "coverage": len(set(titles)) / len(articles),
            }
        )
    return pd.DataFrame(rows)
