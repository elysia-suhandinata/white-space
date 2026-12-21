"""Score the curiosity slider at five positions on validation.

For each curiosity in [-1, -0.5, 0, 0.5, 1] we build a recommender that
reranks the behavioural top 100 by the blend defined in
white_space.recommend.curiosity_rerank, then evaluate it with
white_space.evaluate.evaluate on the validation split.

Also redraws results/figures/relevance_novelty.png to overlay the slider
positions as a connected line on top of the baseline / fine-tuned points.

Run after scripts/run_baselines.py, scripts/train.py and
scripts/disagreement.py:
    uv run scripts/slider_eval.py
"""

import time

import numpy as np
import pandas as pd

from build_dataset import PROCESSED_DIR, PROJECT_ROOT
from white_space.evaluate import evaluate, surprise_scores
from white_space.recommend import K, curiosity_rerank

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
BASELINES_CSV = RESULTS_DIR / "baselines.csv"
FINETUNED_CSV = RESULTS_DIR / "finetuned.csv"
SLIDER_CSV = RESULTS_DIR / "slider.csv"

EMBEDDINGS_DIR = PROCESSED_DIR / "embeddings"
SEMANTIC_EMB = EMBEDDINGS_DIR / "BAAI__bge-small-en-v1.5.npz"
BEHAVIORAL_EMB = EMBEDDINGS_DIR / "bge_small_finetuned.npz"

CURIOSITY_POSITIONS = [0.0, 0.25, 0.5, 0.75, 1.0]
POSITION_LABELS = {
    0.00: "Familiar",
    0.25: "Familiar-ish",
    0.50: "Balanced",
    0.75: "Unexpected-ish",
    1.00: "Unexpected",
}


def make_recommender(
    beh_emb: np.ndarray,
    sem_emb: np.ndarray,
    surprise: np.ndarray,
    articles: list[str],
    title_to_idx: dict[str, int],
    curiosity: float,
):
    """Wrap curiosity_rerank in the (source -> list[str]) shape evaluate expects."""
    def recommend(source: str) -> list[str]:
        si = title_to_idx[source]
        picks = curiosity_rerank(beh_emb, sem_emb, surprise, si, curiosity, k=K)
        return [articles[j] for j in picks]
    return recommend


def main() -> None:
    splits = {
        name: pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")
        for name in ("train", "validation", "test")
    }
    train, validation = splits["train"], splits["validation"]
    articles = sorted(
        pd.concat([s[col] for s in splits.values() for col in ("prev", "curr")])
        .unique()
        .tolist()
    )
    print(f"Articles: {len(articles):,}. Validation sources: "
          f"{validation['prev'].nunique():,}")

    sem = np.load(SEMANTIC_EMB, allow_pickle=False)
    beh = np.load(BEHAVIORAL_EMB, allow_pickle=False)
    if sem["titles"].tolist() != articles or beh["titles"].tolist() != articles:
        raise RuntimeError("Embedding title lists don't match the current article set.")
    sem_emb = sem["embeddings"]
    beh_emb = beh["embeddings"]
    print(f"Loaded embeddings: {beh_emb.shape}")

    surprise = surprise_scores(train, articles).to_numpy()
    title_to_idx = {t: i for i, t in enumerate(articles)}

    tables = []
    for c in CURIOSITY_POSITIONS:
        print(f"\nCuriosity {c:+.1f} ({POSITION_LABELS[c]})...")
        start = time.perf_counter()
        recommend = make_recommender(
            beh_emb, sem_emb, surprise, articles, title_to_idx, c,
        )
        table = evaluate(recommend, validation, train, articles)
        table = table.assign(curiosity=c, position=POSITION_LABELS[c])
        tables.append(table)
        print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print(f"  took {time.perf_counter() - start:.1f}s")

    results = pd.concat(tables, ignore_index=True)
    results = results[
        ["curiosity", "position"]
        + [c for c in results.columns if c not in ("curiosity", "position")]
    ]
    SLIDER_CSV.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(SLIDER_CSV, index=False)
    print(f"\nSaved {SLIDER_CSV}")

    redraw_relevance_novelty(results)


def redraw_relevance_novelty(slider_results: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    baselines = pd.read_csv(BASELINES_CSV)
    finetuned = pd.read_csv(FINETUNED_CSV)
    scores = pd.concat([baselines, finetuned], ignore_index=True)
    hard = scores[scores["group"] == "not_reverse_in_train"].copy()
    hard = hard.dropna(subset=["novelty", "ndcg_at_10"])

    slider_hard = slider_results[
        slider_results["group"] == "not_reverse_in_train"
    ].copy().sort_values("curiosity")
    slider_hard = slider_hard.dropna(subset=["novelty", "ndcg_at_10"])

    fig, ax = plt.subplots(figsize=(8.5, 5.8))

    # Baselines as blue dots; fine-tuned as the red dot.
    for _, row in hard.iterrows():
        is_finetuned = row["baseline"] == "bge_small_finetuned"
        ax.scatter(
            row["novelty"], row["ndcg_at_10"],
            s=90 if is_finetuned else 55,
            color="#d62728" if is_finetuned else "#1f77b4",
            edgecolor="black", linewidth=0.6, zorder=3,
        )
        ax.annotate(
            row["baseline"], (row["novelty"], row["ndcg_at_10"]),
            xytext=(6, 4), textcoords="offset points", fontsize=9,
        )

    # Slider curve on top.
    if not slider_hard.empty:
        ax.plot(
            slider_hard["novelty"], slider_hard["ndcg_at_10"],
            color="#e3b873", linewidth=1.6, marker="o",
            markerfacecolor="#e3b873", markeredgecolor="black",
            markeredgewidth=0.5, label="Curiosity slider", zorder=4,
        )
        for _, row in slider_hard.iterrows():
            ax.annotate(
                row["position"],
                (row["novelty"], row["ndcg_at_10"]),
                xytext=(6, -4), textcoords="offset points", fontsize=8,
                color="#9a7a3f",
            )
        ax.legend(loc="lower right", fontsize=9)

    ax.set_xlabel("Novelty (mean -log2 popularity of recommended articles)")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Relevance vs novelty on not_reverse_in_train")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = FIGURES_DIR / "relevance_novelty.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
