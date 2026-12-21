"""Core recommendation logic for the demo app, kept free of filesystem
and model loading so it can be unit-tested with hand-made arrays.

Two concepts:

- top-10 side-by-side: given one source article, rank every other article
  under two sets of L2-normalized embeddings (semantic baseline and
  behavioural fine-tuned), label each recommended article by which model
  it came from, and build a rank-difference table.

- white-space topics: given a folder of notes' embeddings and the full
  article embeddings, find articles that several notes agree on but that
  the notes themselves do not already cover.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

K = 10


def top_k(embeddings: np.ndarray, source_idx: int, k: int = K) -> list[int]:
    """Indices of the k rows most similar to row source_idx, source excluded.

    Rows must be L2-normalized so the dot product equals cosine similarity.
    """
    sims = embeddings @ embeddings[source_idx]
    sims = sims.copy()
    sims[source_idx] = -np.inf
    top = np.argpartition(-sims, k)[:k]
    return top[np.argsort(-sims[top])].tolist()


def rank_against_source(
    embeddings: np.ndarray, source_idx: int, k: int = K,
) -> tuple[list[int], np.ndarray]:
    """One pass over the article set that returns both the top-k and the
    full rank-of-every-row array (best = 1). The source row is masked out
    before sorting so its own rank should not be read."""
    sims = embeddings @ embeddings[source_idx]
    sims = sims.copy()
    sims[source_idx] = -np.inf
    order = np.argsort(-sims, kind="stable")
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1)
    return order[:k].tolist(), ranks


def label_recommendations(
    behavioral: list[str], semantic: list[str]
) -> dict[str, str]:
    """Return rec -> 'both' | 'behavioral only' | 'semantic only' for every
    article that appears in either list."""
    b, s = set(behavioral), set(semantic)
    labels: dict[str, str] = {}
    for r in b | s:
        if r in b and r in s:
            labels[r] = "both"
        elif r in b:
            labels[r] = "behavioral only"
        else:
            labels[r] = "semantic only"
    return labels


def rank_table(
    recs: list[str],
    behavioral_ranks: dict[str, int],
    semantic_ranks: dict[str, int],
) -> list[dict]:
    """One row per recommended article with its true rank under each model
    across the full article set (not just within the top-k). The caller
    supplies these as dicts, e.g. built from `rank_against_source`.

    rank_difference = semantic_rank - behavioral_rank, so a large positive
    number means the behavioural model ranks the article far higher than
    the semantic baseline does. Rows come back sorted by rank_difference,
    largest first."""
    rows = [
        {
            "article": r,
            "behavioral_rank": int(behavioral_ranks[r]),
            "semantic_rank": int(semantic_ranks[r]),
            "rank_difference": int(semantic_ranks[r] - behavioral_ranks[r]),
        }
        for r in recs
    ]
    rows.sort(key=lambda row: -row["rank_difference"])
    return rows


def normalise_title(title: str) -> str:
    """Letters and digits only, lowercased, so 'John Coltrane',
    'john-coltrane' and 'John_Coltrane' all compare equal."""
    return re.sub(r"[^a-z0-9]", "", title.lower())


@dataclass
class TopicSuggestion:
    article: str
    votes: int                       # how many notes picked this article
    notes: list[str] = field(default_factory=list)
    best_score: float = 0.0          # highest cosine across those notes


def whitespace_topics(
    note_embeddings: np.ndarray,
    note_titles: list[str],
    article_embeddings: np.ndarray,
    article_titles: list[str],
    k_per_note: int = 15,
    top_n: int = 15,
    covered_similarity_threshold: float = 0.85,
) -> list[TopicSuggestion]:
    """Topics the notes should cover but don't.

    For every note, take the top k_per_note nearest articles under the
    passed-in embeddings. Pool the picks across notes. Drop any article
    whose title already matches a note or whose best cosine to any note
    is at or above covered_similarity_threshold. Return the top_n of what
    is left, sorted by vote count with cosine as the tiebreaker.
    """
    covered_names = {normalise_title(nt) for nt in note_titles}
    sims = article_embeddings @ note_embeddings.T  # (n_articles, n_notes)
    high_sim_cover = sims.max(axis=1) >= covered_similarity_threshold

    pool: dict[str, TopicSuggestion] = {}
    for ni, nt in enumerate(note_titles):
        scores = sims[:, ni]
        top_idx = np.argpartition(-scores, k_per_note)[:k_per_note]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        for ai in top_idx:
            article = article_titles[ai]
            if normalise_title(article) in covered_names or high_sim_cover[ai]:
                continue
            score = float(scores[ai])
            entry = pool.get(article)
            if entry is None:
                pool[article] = TopicSuggestion(
                    article=article, votes=1, notes=[nt], best_score=score,
                )
            else:
                entry.votes += 1
                entry.notes.append(nt)
                entry.best_score = max(entry.best_score, score)

    ranked = sorted(pool.values(), key=lambda t: (-t.votes, -t.best_score))
    return ranked[:top_n]
