"""Fine-tune BAAI/bge-small-en-v1.5 on train click pairs.

One shared encoder is pushed so a source article's intro embeds close to
the intros of the articles readers actually click to, using in-batch
contrastive loss. Pairs are sampled from train with weight = share.

End-to-end smoke test (small, writes no results row, no embedding cache):
    uv run scripts/train.py --smoke

Full run (Colab GPU):
    uv run scripts/train.py
"""

import argparse
import csv
import time

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW

from build_dataset import PROCESSED_DIR, PROJECT_ROOT
from run_baselines import _mps_linear_works, dense_cosine_baseline, load_texts
from white_space.evaluate import evaluate
from white_space.loss import contrastive_loss

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_SAVE_DIR = PROJECT_ROOT / "models" / "bge-small-clicks"
LOSS_PATH = PROJECT_ROOT / "results" / "train_loss.csv"
EMBEDDINGS_DIR = PROCESSED_DIR / "embeddings"
EMBEDDING_CACHE = EMBEDDINGS_DIR / "bge_small_finetuned.npz"
BASELINE_NAME = "bge_small_finetuned"
PRINT_EVERY = 100
SMOKE_MAX_PAIRS = 2_000
SMOKE_BATCH_SIZE = 32
SMOKE_ARTICLES = 2_000
SMOKE_VAL_SOURCES = 200


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-pairs", type=int, default=500_000)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--max-seq-length", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda", "mps"]
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help=(
            f"End-to-end check: train on {SMOKE_MAX_PAIRS} pairs with batch "
            f"size {SMOKE_BATCH_SIZE}, then embed only {SMOKE_ARTICLES} "
            f"articles, score on {SMOKE_VAL_SOURCES} validation sources, "
            "and write nothing to results/finetuned.csv or the embedding cache."
        ),
    )
    p.add_argument(
        "--split", choices=("validation", "test"), default="validation",
        help="Which held-out split to evaluate against. Default: validation.",
    )
    p.add_argument(
        "--eval-only", action="store_true",
        help=(
            "Skip training and the embedding re-computation; load the "
            "cached embeddings in data/processed/embeddings/ and evaluate "
            "against --split. Appends to results/finetuned.csv for "
            "validation, results/test_finetuned.csv for test."
        ),
    )
    return p.parse_args()


def resolve_device(choice: str) -> str:
    if choice != "auto":
        return choice
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available() and _mps_linear_works():
        return "mps"
    return "cpu"


def encode_with_grad(model, texts: list[str], device: str) -> torch.Tensor:
    """SentenceTransformer forward that keeps gradients.

    model.encode() runs under no_grad and detaches; we tokenize and then
    call the module chain directly so backprop can flow.
    """
    features = model.tokenize(texts)
    features = {
        k: v.to(device) for k, v in features.items() if isinstance(v, torch.Tensor)
    }
    return model(features)["sentence_embedding"]


def train_epoch(
    model,
    optimizer,
    pairs: pd.DataFrame,
    title_to_text: dict[str, str],
    args: argparse.Namespace,
    device: str,
    start_step: int,
    loss_writer: csv.writer,
    loss_file,
) -> int:
    model.train()
    sources = pairs["prev"].to_numpy()
    targets = pairs["curr"].to_numpy()
    step = start_step
    total_steps = start_step + (len(pairs) + args.batch_size - 1) // args.batch_size

    for begin in range(0, len(pairs), args.batch_size):
        end = min(begin + args.batch_size, len(pairs))
        # In-batch contrastive loss needs at least two examples to have negatives.
        if end - begin < 2:
            break
        src = [title_to_text[t] for t in sources[begin:end]]
        tgt = [title_to_text[t] for t in targets[begin:end]]

        src_emb = encode_with_grad(model, src, device)
        tgt_emb = encode_with_grad(model, tgt, device)
        loss = contrastive_loss(src_emb, tgt_emb, temperature=args.temperature)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_val = loss.item()
        loss_writer.writerow([step, f"{loss_val:.6f}"])
        loss_file.flush()  # so a live tail or crash leaves a complete curve

        is_last = step + 1 == total_steps
        if step % PRINT_EVERY == 0 or is_last:
            print(f"step {step:>6}  loss {loss_val:.4f}")
        step += 1

    return step


def embed_all(
    model, texts: list[str], device: str, batch_size: int
) -> np.ndarray:
    """L2-normalized embeddings for every article (no grad)."""
    model.eval()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
        device=device,
    )
    return embeddings.astype(np.float32)


def results_path_for(split: str) -> "Path":
    """validation -> results/finetuned.csv; test -> results/test_finetuned.csv."""
    stem = "finetuned" if split == "validation" else f"{split}_finetuned"
    return PROJECT_ROOT / "results" / f"{stem}.csv"


def append_result_row(table: pd.DataFrame, split: str) -> None:
    """Add this run's rows to the appropriate finetuned CSV, creating it
    if needed."""
    out = results_path_for(split)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        existing = pd.read_csv(out)
        combined = pd.concat([existing, table], ignore_index=True)
    else:
        combined = table
    combined.to_csv(out, index=False)
    return out


def smoke_subset(
    full_articles: list[str],
    validation: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[list[str], pd.DataFrame]:
    """Shrink validation to SMOKE_VAL_SOURCES sources and articles to about
    SMOKE_ARTICLES titles (chosen sources + their click targets, padded with
    random others). Training still samples from the full train pairs."""
    val_sources = validation["prev"].unique()
    picked = rng.choice(
        val_sources,
        size=min(SMOKE_VAL_SOURCES, len(val_sources)),
        replace=False,
    ).tolist()
    small_val = validation[validation["prev"].isin(picked)].reset_index(drop=True)
    needed = set(picked) | set(small_val["curr"])
    remaining = [a for a in full_articles if a not in needed]
    extras = rng.choice(
        np.array(remaining, dtype=object),
        size=min(max(0, SMOKE_ARTICLES - len(needed)), len(remaining)),
        replace=False,
    ).tolist()
    return sorted(needed | set(extras)), small_val


def _eval_from_cache(split: str) -> None:
    """Load the cached fine-tuned embeddings and evaluate on `split`.

    Skips training, model loading, and re-embedding. Used by the
    --eval-only path and for the test-set run."""
    if not EMBEDDING_CACHE.exists():
        raise SystemExit(
            f"Expected cached embeddings at {EMBEDDING_CACHE}. Run "
            "scripts/train.py (without --eval-only) once first."
        )
    splits = {
        name: pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")
        for name in ("train", "validation", "test")
    }
    train, evalsplit = splits["train"], splits[split]
    full_articles = sorted(
        pd.concat([s[c] for s in splits.values() for c in ("prev", "curr")])
        .unique()
        .tolist()
    )
    data = np.load(EMBEDDING_CACHE, allow_pickle=False)
    if data["titles"].tolist() != full_articles:
        raise SystemExit(
            f"Cached embeddings at {EMBEDDING_CACHE} do not match the "
            "current article set. Re-run scripts/train.py to refresh."
        )
    embeddings = data["embeddings"]
    print(
        f"Loaded {len(full_articles):,} cached fine-tuned embeddings "
        f"({embeddings.shape[1]} dims). Evaluating on {split}."
    )
    recommend = dense_cosine_baseline(embeddings, full_articles)
    table = evaluate(recommend, evalsplit, train, full_articles)
    table = table.assign(baseline=BASELINE_NAME)
    table = table[["baseline"] + [c for c in table.columns if c != "baseline"]]
    print()
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    out = append_result_row(table, split)
    print(f"\nAppended to {out}")


def main() -> None:
    args = parse_args()
    if args.eval_only:
        _eval_from_cache(args.split)
        return
    if args.smoke:
        # Force the shrunk settings regardless of what the user passed.
        args.max_pairs = SMOKE_MAX_PAIRS
        args.batch_size = SMOKE_BATCH_SIZE
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"Device: {device}")
    print(f"Args: {vars(args)}")

    # Lazy to keep --help snappy and avoid importing torch extras if missing.
    from sentence_transformers import SentenceTransformer

    splits = {
        name: pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")
        for name in ("train", "validation", "test")
    }
    train, validation = splits["train"], splits[args.split]
    full_articles = sorted(
        pd.concat([s[c] for s in splits.values() for c in ("prev", "curr")])
        .unique()
        .tolist()
    )
    print(f"Articles: {len(full_articles):,}. Train pairs: {len(train):,}")

    # title_to_text covers every article so training can look up any pair,
    # even in smoke mode where the eval article list is smaller.
    full_texts = load_texts(full_articles)
    title_to_text = dict(zip(full_articles, full_texts))

    if args.smoke:
        rng = np.random.default_rng(args.seed)
        articles, validation = smoke_subset(full_articles, validation, rng)
        texts = [title_to_text[t] for t in articles]
        print(
            f"Smoke: {len(articles):,} articles, "
            f"{validation['prev'].nunique():,} validation sources, "
            f"{len(validation):,} validation rows"
        )
    else:
        articles, texts = full_articles, full_texts

    model = SentenceTransformer(MODEL_NAME, device=device)
    model.max_seq_length = args.max_seq_length

    optimizer = AdamW(model.parameters(), lr=args.lr)

    LOSS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOSS_PATH.open("w", newline="") as f:
        loss_writer = csv.writer(f)
        loss_writer.writerow(["step", "loss"])

        step = 0
        start_time = time.perf_counter()
        for epoch in range(args.epochs):
            pairs = train.sample(
                n=args.max_pairs,
                weights="share",
                replace=True,
                random_state=args.seed + epoch,
            ).reset_index(drop=True)
            print(f"Epoch {epoch + 1}/{args.epochs}: {len(pairs):,} pairs")
            step = train_epoch(
                model,
                optimizer,
                pairs,
                title_to_text,
                args,
                device,
                step,
                loss_writer,
                f,
            )
        print(
            f"Training done: {step} steps in "
            f"{time.perf_counter() - start_time:.1f}s"
        )

    MODEL_SAVE_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_SAVE_DIR))
    print(f"Saved model to {MODEL_SAVE_DIR}")

    print("Embedding all articles with the fine-tuned model...")
    start_embed = time.perf_counter()
    embeddings = embed_all(
        model, texts, device, batch_size=max(args.batch_size, 64)
    )
    print(
        f"Embedded {len(articles):,} articles in "
        f"{time.perf_counter() - start_embed:.1f}s"
    )

    if not args.smoke:
        EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(EMBEDDING_CACHE, titles=np.array(articles), embeddings=embeddings)
        print(f"Saved embeddings to {EMBEDDING_CACHE}")

    recommend = dense_cosine_baseline(embeddings, articles)
    table = evaluate(recommend, validation, train, articles)
    table = table.assign(baseline=BASELINE_NAME)
    table = table[["baseline"] + [c for c in table.columns if c != "baseline"]]

    print()
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    if args.smoke:
        print("\nSmoke run: nothing appended to results/finetuned.csv")
    else:
        out = append_result_row(table, args.split)
        print(f"\nAppended to {out}")


if __name__ == "__main__":
    main()
