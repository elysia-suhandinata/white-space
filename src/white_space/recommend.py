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


def _sims_and_ranks(
    embeddings: np.ndarray, source_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Similarities to source (with source masked to -inf), and the full
    rank array (best = 1). Shared helper for the curiosity reranker."""
    sims = embeddings @ embeddings[source_idx]
    sims = sims.copy()
    sims[source_idx] = -np.inf
    order = np.argsort(-sims, kind="stable")
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1)
    return sims, ranks


CURIOSITY_POOL_PER_MODEL = 50
CURIOSITY_UNEXPECTED_FLOOR = 30
CURIOSITY_DISCOVERY_WEIGHT = 1.0  # weight on (r_text - r_click) at t=1
CURIOSITY_NOVELTY_WEIGHT = 10.0   # weight on normalised novelty at t=1


def curiosity_rerank(
    behavioral_emb: np.ndarray,
    semantic_emb: np.ndarray,
    surprise: np.ndarray,
    source_idx: int,
    curiosity: float,
    k: int = K,
) -> list[int]:
    """Re-rank candidates by sliding between text similarity and click
    behaviour, within a small pool so the signal from a one-rank swap is
    not drowned out by near-ties on 100k articles.

    Candidate pool = union of each model's top 50 neighbours (deduped).
    Within the pool each candidate gets two integer ranks (1 = best):
    `r_text` under the semantic model and `r_click` under the behavioural
    one.

    `curiosity` moves on [0, 1]:

        t = 0    Familiar       order by r_text only
                                (top 10 = text model's top 10)
        t = 0.5  Balanced       order by r_click only, the default
                                (top 10 = click-trained's top 10)
        t = 1    Unexpected     order by r_click minus a discovery bonus
                                (r_text - r_click) and a novelty bonus,
                                restricted to the click-trained top 30

    For t in (0, 0.5) we linearly interpolate the two rank keys; for t in
    (0.5, 1) we linearly fade in both bonuses and the top-30 restriction.
    Returns the top `k` article indices, best first.
    """
    t = float(np.clip(curiosity, 0.0, 1.0))

    beh_sims = behavioral_emb @ behavioral_emb[source_idx]
    sem_sims = semantic_emb @ semantic_emb[source_idx]
    beh_sims = beh_sims.copy()
    sem_sims = sem_sims.copy()
    beh_sims[source_idx] = -np.inf
    sem_sims[source_idx] = -np.inf

    beh_top50 = np.argpartition(-beh_sims, CURIOSITY_POOL_PER_MODEL)[:CURIOSITY_POOL_PER_MODEL]
    beh_top50 = beh_top50[np.argsort(-beh_sims[beh_top50])]
    sem_top50 = np.argpartition(-sem_sims, CURIOSITY_POOL_PER_MODEL)[:CURIOSITY_POOL_PER_MODEL]
    sem_top50 = sem_top50[np.argsort(-sem_sims[sem_top50])]

    pool = np.unique(np.concatenate([beh_top50, sem_top50]))

    # Ranks within the pool, 1 = best. argsort over pool sims gives the
    # order; filling inverse-of-order with 1..N gives the rank array.
    pool_beh = beh_sims[pool]
    pool_sem = sem_sims[pool]
    beh_order = np.argsort(-pool_beh, kind="stable")
    sem_order = np.argsort(-pool_sem, kind="stable")
    r_click = np.empty(len(pool), dtype=np.float64)
    r_click[beh_order] = np.arange(1, len(pool) + 1)
    r_text = np.empty(len(pool), dtype=np.float64)
    r_text[sem_order] = np.arange(1, len(pool) + 1)

    if t <= 0.5:
        # Blend the two rank keys. w=0 at t=0 (text only), w=1 at t=0.5
        # (click only). Pool stays the full union.
        w = 2.0 * t
        score = (1 - w) * r_text + w * r_click
        order = np.argsort(score, kind="stable")[:k]
        return pool[order].tolist()

    # t in (0.5, 1]: restrict to click-trained top floor, then subtract
    # the two bonuses with strength u (0 at Balanced, 1 at Unexpected).
    u = 2.0 * (t - 0.5)
    beh_topN = beh_top50[:CURIOSITY_UNEXPECTED_FLOOR]
    mask = np.isin(pool, beh_topN)
    sub_pool = pool[mask]
    sub_rc = r_click[mask]
    sub_rt = r_text[mask]
    sub_surprise = surprise[sub_pool]
    span = sub_surprise.max() - sub_surprise.min()
    if span > 0:
        novelty_norm = (sub_surprise - sub_surprise.min()) / span
    else:
        novelty_norm = np.zeros_like(sub_surprise)

    discovery_bonus = (sub_rt - sub_rc)        # positive when text ranks worse
    score = sub_rc - u * CURIOSITY_DISCOVERY_WEIGHT * discovery_bonus \
                   - u * CURIOSITY_NOVELTY_WEIGHT * novelty_norm
    order = np.argsort(score, kind="stable")[:k]
    return sub_pool[order].tolist()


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


def search_titles(
    titles: list[str],
    popularity: dict[str, int],
    query: str,
    limit: int = 20,
) -> list[str]:
    """Order titles for a search box: exact match first, then prefix match,
    then any substring match. Within each group, more-clicked articles win.

    Match is case-insensitive and compares against the human-readable form
    (underscores swapped for spaces), so the user can type the query the
    way they would say it out loud."""
    q = query.strip().lower()
    if not q:
        return []
    exact: list[str] = []
    prefix: list[str] = []
    other: list[str] = []
    for t in titles:
        td = t.replace("_", " ").lower()
        if td == q:
            exact.append(t)
        elif td.startswith(q):
            prefix.append(t)
        elif q in td:
            other.append(t)

    def by_pop(xs: list[str]) -> list[str]:
        return sorted(xs, key=lambda t: -popularity.get(t, 0))

    return (by_pop(exact) + by_pop(prefix) + by_pop(other))[:limit]


def pool_suggestions(
    note_embeddings: np.ndarray,
    note_titles: list[str],
    article_embeddings: np.ndarray,
    article_titles: list[str],
    k_per_note: int = 15,
) -> dict[str, TopicSuggestion]:
    """Raw pooled top-k-per-note across the article set, with no coverage
    filtering. Returns article -> suggestion, each carrying its vote count
    (how many notes picked it), the list of those notes, and the best
    cosine achieved across them. The caller decides what counts as
    covered; this keeps the pooling independent of that policy."""
    sims = article_embeddings @ note_embeddings.T  # (n_articles, n_notes)
    pool: dict[str, TopicSuggestion] = {}
    for ni, nt in enumerate(note_titles):
        scores = sims[:, ni]
        top_idx = np.argpartition(-scores, k_per_note)[:k_per_note]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        for ai in top_idx:
            article = article_titles[ai]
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
    return pool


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
