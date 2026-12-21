"""Score baselines on validation or test.

Four use clicks only: popularity, reverse_clicks, co_target, co_target_weighted.
Four use article intros: tfidf and three pretrained sentence-embedding models
(all-MiniLM-L6-v2, all-mpnet-base-v2, BAAI/bge-small-en-v1.5). Sentence-model
embeddings are cached in data/processed/embeddings/ so each model runs once.

Run scripts/build_dataset.py and scripts/fetch_text.py first, then:
    uv run scripts/run_baselines.py
    uv run scripts/run_baselines.py --split test
"""

import argparse
import functools
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from build_dataset import PROCESSED_DIR, PROJECT_ROOT
from white_space.evaluate import K, evaluate
TEXT_PATH = PROCESSED_DIR / "article_text.parquet"
EMBEDDINGS_DIR = PROCESSED_DIR / "embeddings"

SENTENCE_MODELS = [
    "all-MiniLM-L6-v2",
    "all-mpnet-base-v2",
    "BAAI/bge-small-en-v1.5",
]

# Override the auto-detected embedding device. None keeps auto; set to
# "cpu", "mps" or "cuda" to force it.
PREFERRED_DEVICE: str | None = None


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


def load_texts(articles: list[str]) -> list[str]:
    """Intros aligned to `articles`. Missing articles (43 of them) get ""."""
    df = pd.read_parquet(TEXT_PATH).set_index("title")
    return df["text"].reindex(articles).fillna("").tolist()


def _mps_linear_works() -> bool:
    """Does nn.Linear actually run on MPS on this machine?

    On torch 2.15 + macOS 14.5 it crashes with a C++ NSException that kills
    the Python process, so a try/except inline is useless. We isolate the
    probe in a subprocess and only trust MPS when it exits cleanly.
    """
    probe = (
        "import torch, torch.nn as nn\n"
        "x = torch.randn(2, 4, device='mps')\n"
        "nn.Linear(4, 4).to('mps')(x).sum().item()\n"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


def device_name() -> str:
    if PREFERRED_DEVICE is not None:
        return PREFERRED_DEVICE
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available() and _mps_linear_works():
        return "mps"
    return "cpu"


def embed_articles(
    model_name: str, articles: list[str], texts: list[str], device: str
) -> np.ndarray:
    """L2-normalized embeddings, one row per article in `articles` order.

    Cached to disk alongside the title list so a mismatch forces a recompute.
    """
    safe = model_name.replace("/", "__")
    cache = EMBEDDINGS_DIR / f"{safe}.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        if data["titles"].tolist() == articles:
            dims = data["embeddings"].shape[1]
            print(f"[{model_name}] cached embeddings ({dims} dims)")
            return data["embeddings"]
        print(f"[{model_name}] cache title list stale, recomputing")

    # Lazy import so the click-only baselines don't pay for this.
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    start = time.perf_counter()
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,  # cosine sim == dot product
        convert_to_numpy=True,
    ).astype(np.float32)
    elapsed = time.perf_counter() - start
    print(f"[{model_name}] embedded {len(articles):,} articles in "
          f"{elapsed:.1f}s on {device} ({embeddings.shape[1]} dims)")

    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, titles=np.array(articles), embeddings=embeddings)
    return embeddings


def top_k_from_sims(sims: np.ndarray, self_idx: int, articles: list[str]) -> list[str]:
    """Indices of the K largest sims, source excluded, best first."""
    sims = sims.copy()
    sims[self_idx] = -np.inf
    top = np.argpartition(-sims, K)[:K]
    top = top[np.argsort(-sims[top])]
    return [articles[j] for j in top]


def dense_cosine_baseline(embeddings: np.ndarray, articles: list[str]):
    """Rank every article by dot product (rows are L2-normalized)."""
    title_to_idx = {t: i for i, t in enumerate(articles)}

    @functools.cache
    def recommend(source: str) -> list[str]:
        i = title_to_idx[source]
        sims = embeddings @ embeddings[i]
        return top_k_from_sims(sims, i, articles)

    return recommend


def tfidf_baseline(texts: list[str], articles: list[str]):
    """Fit TF-IDF on the intros, L2-normalize rows, rank by sparse dot product.

    The 43 articles with no text stay zero vectors, so their recommendations
    end up arbitrary (every candidate ties at 0); we accept that.
    """
    start = time.perf_counter()
    matrix = TfidfVectorizer().fit_transform(texts)
    matrix = normalize(matrix, norm="l2", axis=1, copy=False)
    elapsed = time.perf_counter() - start
    print(f"[tfidf] fit on {len(articles):,} articles in {elapsed:.1f}s "
          f"({matrix.shape[1]:,} vocab)")

    title_to_idx = {t: i for i, t in enumerate(articles)}

    @functools.cache
    def recommend(source: str) -> list[str]:
        i = title_to_idx[source]
        sims = (matrix @ matrix[i].T).toarray().ravel()
        return top_k_from_sims(sims, i, articles)

    return recommend


def results_path_for(split: str) -> "Path":
    """validation -> results/baselines.csv; test -> results/test_baselines.csv."""
    stem = "baselines" if split == "validation" else f"{split}_baselines"
    return PROJECT_ROOT / "results" / f"{stem}.csv"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--split", choices=("validation", "test"), default="validation",
        help="Which held-out split to score against. Default: validation.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    splits = {
        name: pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")
        for name in ("train", "validation", "test")
    }
    train, held_out = splits["train"], splits[args.split]
    # The full article set: every title in any split.
    articles = sorted(
        pd.concat([s[col] for s in splits.values() for col in ("prev", "curr")])
        .unique()
        .tolist()
    )
    print(f"Articles: {len(articles):,}. {args.split.title()} sources: "
          f"{held_out['prev'].nunique():,}")

    texts = load_texts(articles)
    missing = sum(1 for t in texts if not t)
    print(f"Articles with no text: {missing}")

    device = device_name()
    print(f"Device: {device}")

    baselines = {
        "popularity": popularity_baseline(train),
        "reverse_clicks": reverse_clicks_baseline(train),
        "co_target": co_target_baseline(train),
        "co_target_weighted": co_target_baseline(train, weighted=True),
        "tfidf": tfidf_baseline(texts, articles),
    }
    for model_name in SENTENCE_MODELS:
        embeddings = embed_articles(model_name, articles, texts, device)
        baselines[model_name] = dense_cosine_baseline(embeddings, articles)

    tables = []
    for name, recommend in baselines.items():
        lengths = pd.Series([len(recommend(s)) for s in held_out["prev"].unique()])
        print(f"{name}: {(lengths < K).mean():.1%} of sources get fewer than {K} "
              f"recommendations, {(lengths == 0).mean():.1%} get none")
        table = evaluate(recommend, held_out, train, articles)
        tables.append(table.assign(baseline=name))

    results = pd.concat(tables, ignore_index=True)
    results = results[["baseline"] + [c for c in results.columns if c != "baseline"]]

    out = results_path_for(args.split)
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)

    print()
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
