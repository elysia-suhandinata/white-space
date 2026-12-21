"""Compare the fine-tuned encoder to its pretrained starting point.

For every source in the chosen split (validation or test) we take the
top 10 recommendations under the baseline BAAI/bge-small-en-v1.5
embeddings and under bge_small_finetuned, then label each recommended
article:
    both             in both top-10 lists
    behavioral_only  only in the fine-tuned top-10
    semantic_only    only in the baseline top-10

For each label we report how many recommendations, the fraction that are
real clicked targets in the chosen split, and mean novelty, both over
all pairs and over the not_reverse_in_train subset (the harder split:
pairs whose reverse edge is not already in train).

We also draw two figures to results/figures/ (validation only):
    relevance_novelty.png   NDCG@10 vs novelty on not_reverse_in_train
    train_loss.png          the fine-tuning loss curve, smoothed

Run after scripts/run_baselines.py and scripts/train.py:
    uv run scripts/disagreement.py
    uv run scripts/disagreement.py --split test
"""

import argparse

import numpy as np
import pandas as pd

from build_dataset import PROCESSED_DIR, PROJECT_ROOT
from white_space.evaluate import K, surprise_scores

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
EMBEDDINGS_DIR = PROCESSED_DIR / "embeddings"
BASELINE_EMB = EMBEDDINGS_DIR / "BAAI__bge-small-en-v1.5.npz"
FINETUNED_EMB = EMBEDDINGS_DIR / "bge_small_finetuned.npz"
BASELINES_CSV = RESULTS_DIR / "baselines.csv"
FINETUNED_CSV = RESULTS_DIR / "finetuned.csv"
LOSS_CSV = RESULTS_DIR / "train_loss.csv"


def disagreement_path(split: str):
    stem = "disagreement" if split == "validation" else f"{split}_disagreement"
    return RESULTS_DIR / f"{stem}.csv"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--split", choices=("validation", "test"), default="validation",
        help="Which held-out split to use. Default: validation.",
    )
    return p.parse_args()

LABELS = ["both", "behavioral_only", "semantic_only"]


def load_embeddings(path, articles: list[str]) -> np.ndarray:
    data = np.load(path, allow_pickle=False)
    if data["titles"].tolist() != articles:
        raise ValueError(f"{path} title list does not match the full article set")
    return data["embeddings"]


def top_k(embeddings: np.ndarray, i: int) -> np.ndarray:
    """Indices of the K most similar articles to article i, source excluded."""
    sims = embeddings @ embeddings[i]
    sims[i] = -np.inf
    top = np.argpartition(-sims, K)[:K]
    return top[np.argsort(-sims[top])]


def summarise(
    recs: list[str],
    hits: list[bool],
    surprise: pd.Series,
) -> dict:
    """Count, fraction that are real clicks, and mean novelty."""
    count = len(recs)
    if count == 0:
        return {"count": 0, "fraction_real": float("nan"), "novelty": float("nan")}
    return {
        "count": count,
        "fraction_real": sum(hits) / count,
        "novelty": float(surprise[recs].mean()),
    }


def main() -> None:
    args = parse_args()
    splits = {
        name: pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")
        for name in ("train", "validation", "test")
    }
    train, validation = splits["train"], splits[args.split]
    articles = sorted(
        pd.concat([s[c] for s in splits.values() for c in ("prev", "curr")])
        .unique()
        .tolist()
    )
    title_to_idx = {t: i for i, t in enumerate(articles)}
    print(f"Articles: {len(articles):,}. {args.split.title()} sources: "
          f"{validation['prev'].nunique():,}")

    baseline_emb = load_embeddings(BASELINE_EMB, articles)
    finetuned_emb = load_embeddings(FINETUNED_EMB, articles)
    print(
        f"Loaded baseline ({baseline_emb.shape[1]} dims) and "
        f"finetuned ({finetuned_emb.shape[1]} dims) embeddings"
    )

    surprise = surprise_scores(train, articles)
    train_pairs = set(zip(train["prev"], train["curr"]))

    # Per-source lookups into validation.
    val_targets: dict[str, set[str]] = {
        source: set(group["curr"])
        for source, group in validation.groupby("prev", sort=False)
    }
    val_targets_hard: dict[str, set[str]] = {
        source: set(group.loc[~group["reverse_in_train"], "curr"])
        for source, group in validation.groupby("prev", sort=False)
    }

    # recs[label][group] holds every recommended title across every source.
    # hits[label][group] holds the matching real-click flags.
    buckets = {label: {"all": [], "not_reverse_in_train": []} for label in LABELS}
    hits = {label: {"all": [], "not_reverse_in_train": []} for label in LABELS}

    # One row per example for the printed tables.
    behavioral_examples: list[tuple[str, list[str]]] = []
    semantic_examples: list[tuple[str, list[str]]] = []

    sources = sorted(validation["prev"].unique().tolist())
    for source in sources:
        si = title_to_idx[source]
        b_top = [articles[j] for j in top_k(baseline_emb, si)]
        f_top = [articles[j] for j in top_k(finetuned_emb, si)]
        b_set, f_set = set(b_top), set(f_top)

        both = sorted(b_set & f_set)
        behavioral_only = [r for r in f_top if r not in b_set]
        semantic_only = [r for r in b_top if r not in f_set]

        for label, recs in (
            ("both", both),
            ("behavioral_only", behavioral_only),
            ("semantic_only", semantic_only),
        ):
            # All pairs: every rec counts; a real click is just rec in val targets.
            buckets[label]["all"].extend(recs)
            hits[label]["all"].extend(r in val_targets.get(source, set()) for r in recs)

            # Hard subset: drop recs where (rec, source) is already a train click,
            # and check against validation targets that are not reverse-in-train.
            hard_recs = [r for r in recs if (r, source) not in train_pairs]
            buckets[label]["not_reverse_in_train"].extend(hard_recs)
            hits[label]["not_reverse_in_train"].extend(
                r in val_targets_hard.get(source, set()) for r in hard_recs
            )

        if behavioral_only and len(behavioral_examples) < 10:
            real = [r for r in behavioral_only if r in val_targets.get(source, set())]
            if real:
                behavioral_examples.append((source, real))

        if semantic_only and len(semantic_examples) < 10:
            fake = [
                r for r in semantic_only if r not in val_targets.get(source, set())
            ]
            if fake:
                semantic_examples.append((source, fake))

    rows = []
    for label in LABELS:
        for group in ("all", "not_reverse_in_train"):
            row = {"label": label, "group": group}
            row.update(summarise(buckets[label][group], hits[label][group], surprise))
            rows.append(row)
    table = pd.DataFrame(rows)

    out = disagreement_path(args.split)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    print()
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved to {out}")

    print("\n10 sources with behavioral_only recs that were real clicks:")
    for source, recs in behavioral_examples:
        print(f"  {source} -> {', '.join(recs)}")

    print("\n10 sources with semantic_only recs that were not real clicks:")
    for source, recs in semantic_examples:
        print(f"  {source} -> {', '.join(recs)}")

    # Figures only redraw for the validation default; test runs just
    # produce the CSV alongside the headline numbers.
    if args.split == "validation":
        make_figures()
    else:
        print("\n--split test: skipped figure regeneration.")


def make_figures() -> None:
    """Draw and save the two matplotlib figures."""
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    baselines = pd.read_csv(BASELINES_CSV)
    finetuned = pd.read_csv(FINETUNED_CSV)
    scores = pd.concat([baselines, finetuned], ignore_index=True)
    hard = scores[scores["group"] == "not_reverse_in_train"].copy()
    # reverse_clicks has no recommendations in this group, so no novelty to plot.
    hard = hard.dropna(subset=["novelty", "ndcg_at_10"])

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for _, row in hard.iterrows():
        is_finetuned = row["baseline"] == "bge_small_finetuned"
        ax.scatter(
            row["novelty"],
            row["ndcg_at_10"],
            s=90 if is_finetuned else 55,
            color="#d62728" if is_finetuned else "#1f77b4",
            edgecolor="black",
            linewidth=0.6,
            zorder=3,
        )
        ax.annotate(
            row["baseline"],
            (row["novelty"], row["ndcg_at_10"]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=9,
        )
    ax.set_xlabel("Novelty (mean -log2 popularity of recommended articles)")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Relevance vs novelty on not_reverse_in_train")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "relevance_novelty.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved {FIGURES_DIR / 'relevance_novelty.png'}")

    loss = pd.read_csv(LOSS_CSV)
    window = max(1, len(loss) // 100)  # ~100 points along the curve
    smoothed = loss["loss"].rolling(window=window, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(loss["step"], loss["loss"], color="#cccccc", linewidth=0.6,
            label="per-step loss")
    ax.plot(loss["step"], smoothed, color="#d62728", linewidth=1.6,
            label=f"rolling mean (window={window})")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Contrastive loss")
    ax.set_title("Fine-tuning loss on click pairs")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "train_loss.png", dpi=150)
    plt.close(fig)
    print(f"Saved {FIGURES_DIR / 'train_loss.png'}")


if __name__ == "__main__":
    main()
