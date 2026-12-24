"""Export per-article candidate pools and title data for the static site.

For every one of the ~100k articles we compute the curiosity slider's
candidate pool — the union of each model's 50 nearest neighbours — and
store, per candidate, its pool-local rank under each model (1 = best).
`curiosity_rerank` reads only these pool-local ranks, so saving them
directly is tiny and reproduces every slider position exactly.

Outputs under site/data/:

    titles.json        raw titles (list), index = article id
    clicks_in.bin      uint32 incoming-click count per article; the static
                       JS derives both the search-ranking popularity and
                       the Unexpected-mode novelty score from this
    manifest.json      num_articles, articles_per_shard, top_k_per_model
    pools/shard_XXXX.bin  packed candidate pools for a range of ids

Shard layout (little-endian):

    u32 shard_start_id  (inclusive)
    u32 shard_end_id    (exclusive); count = end - start
    u32 offsets[count + 1]  byte offsets into the file; offsets[i+1] -
                            offsets[i] is article i's pool size in bytes
    pool_entries:
        for each article:
            u8  M        number of candidates (<= 100)
            M × (u32 cand_id, u8 rank_text_pool, u8 rank_click_pool)
            u8[UNEXPECTED_FLOOR]  pool-local indices (0..M-1) of
                                  beh_top50[:floor], in beh_top50 order

`curiosity_rerank` ties tie-break by argpartition order for beh_top50[:30]
but by stable sort for pool-local r_click — a one-off disagreement when
articles have identical embeddings (e.g. near-duplicate titles). Storing
the floor list explicitly keeps the Unexpected branch bit-identical to
the local app in that corner case.
"""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EMBEDDINGS_DIR = PROCESSED_DIR / "embeddings"
SEMANTIC_EMB_PATH = EMBEDDINGS_DIR / "BAAI__bge-small-en-v1.5.npz"
BEHAVIORAL_EMB_PATH = EMBEDDINGS_DIR / "bge_small_finetuned.npz"
TRAIN_PATH = PROCESSED_DIR / "train.parquet"
SITE_DIR = PROJECT_ROOT / "site"
DATA_DIR = SITE_DIR / "data"
POOLS_DIR = DATA_DIR / "pools"

TOP_K_PER_MODEL = 50       # must match recommend.CURIOSITY_POOL_PER_MODEL
UNEXPECTED_FLOOR = 30      # must match recommend.CURIOSITY_UNEXPECTED_FLOOR
ARTICLES_PER_SHARD = 400
BATCH = 256                # source articles per similarity matmul

# Packed record for one pool candidate: 4 + 1 + 1 = 6 bytes.
_REC_DTYPE = np.dtype([("cid", "<u4"), ("rt", "<u1"), ("rc", "<u1")])


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    POOLS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading embeddings...")
    sem = np.load(SEMANTIC_EMB_PATH, allow_pickle=False)
    beh = np.load(BEHAVIORAL_EMB_PATH, allow_pickle=False)
    titles = sem["titles"].tolist()
    if sem["titles"].tolist() != beh["titles"].tolist():
        raise SystemExit("semantic and behavioural caches disagree on titles")
    sem_emb = np.ascontiguousarray(sem["embeddings"], dtype=np.float32)
    beh_emb = np.ascontiguousarray(beh["embeddings"], dtype=np.float32)
    n = sem_emb.shape[0]
    print(f"  {n} articles x {sem_emb.shape[1]} dims")

    print("Loading train.parquet for popularity...")
    train = pd.read_parquet(TRAIN_PATH, columns=["curr", "n"])
    clicks_in = (
        train.groupby("curr")["n"].sum().reindex(titles, fill_value=0).to_numpy()
    )

    print("Writing titles.json and clicks_in.bin...")
    with (DATA_DIR / "titles.json").open("w", encoding="utf-8") as f:
        json.dump(titles, f, ensure_ascii=False, separators=(",", ":"))
    with (DATA_DIR / "clicks_in.bin").open("wb") as f:
        f.write(clicks_in.astype(np.uint32).tobytes())

    num_shards = (n + ARTICLES_PER_SHARD - 1) // ARTICLES_PER_SHARD
    with (DATA_DIR / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "num_articles": n,
                "articles_per_shard": ARTICLES_PER_SHARD,
                "num_shards": num_shards,
                "top_k_per_model": TOP_K_PER_MODEL,
                "unexpected_floor": UNEXPECTED_FLOOR,
            },
            f,
            separators=(",", ":"),
        )
    print(f"Writing {num_shards} shards of up to {ARTICLES_PER_SHARD} articles...")

    t0 = time.time()
    last_report = t0

    for shard_idx in range(num_shards):
        shard_start = shard_idx * ARTICLES_PER_SHARD
        shard_end = min(shard_start + ARTICLES_PER_SHARD, n)
        count = shard_end - shard_start

        # (cand_ids, r_text, r_click, floor_pool_idx) per source article.
        pool_rows: list[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []

        for batch_start in range(shard_start, shard_end, BATCH):
            batch_end = min(batch_start + BATCH, shard_end)
            bidx = np.arange(batch_start, batch_end)
            beh_sims = beh_emb[bidx] @ beh_emb.T  # (b, n)
            sem_sims = sem_emb[bidx] @ sem_emb.T  # (b, n)
            rows = np.arange(len(bidx))
            beh_sims[rows, bidx] = -np.inf
            sem_sims[rows, bidx] = -np.inf

            # Vectorised top-k per row, then sort within the top to keep
            # the rank-within-pool computation stable with the local app.
            beh_top = np.argpartition(-beh_sims, TOP_K_PER_MODEL, axis=1)[
                :, :TOP_K_PER_MODEL
            ]
            sem_top = np.argpartition(-sem_sims, TOP_K_PER_MODEL, axis=1)[
                :, :TOP_K_PER_MODEL
            ]
            row_idx = rows[:, None]
            beh_top = np.take_along_axis(
                beh_top, np.argsort(-beh_sims[row_idx, beh_top], axis=1), axis=1
            )
            sem_top = np.take_along_axis(
                sem_top, np.argsort(-sem_sims[row_idx, sem_top], axis=1), axis=1
            )

            for j in range(len(bidx)):
                pool = np.unique(np.concatenate([beh_top[j], sem_top[j]]))
                pool_beh = beh_sims[j, pool]
                pool_sem = sem_sims[j, pool]
                beh_order = np.argsort(-pool_beh, kind="stable")
                sem_order = np.argsort(-pool_sem, kind="stable")
                r_click = np.empty(len(pool), dtype=np.int64)
                r_click[beh_order] = np.arange(1, len(pool) + 1)
                r_text = np.empty(len(pool), dtype=np.int64)
                r_text[sem_order] = np.arange(1, len(pool) + 1)
                # beh_top[j] is already in curiosity_rerank's order (argpartition
                # + unstable argsort). Its first UNEXPECTED_FLOOR items are the
                # ones the local app slices as the Unexpected pool.
                floor_articles = beh_top[j, :UNEXPECTED_FLOOR]
                pool_pos = np.searchsorted(pool, floor_articles)
                pool_rows.append((pool, r_text, r_click, pool_pos.astype(np.int64)))

            # Free sim matrices before next batch to keep peak memory low.
            del beh_sims, sem_sims

        # Serialize the shard.
        header = struct.pack("<II", shard_start, shard_end)
        data_offset_start = len(header) + 4 * (count + 1)

        blobs: list[bytes] = []
        offsets = [data_offset_start]
        for pool, r_text, r_click, floor_pool_idx in pool_rows:
            m = len(pool)
            if m > 255:
                raise AssertionError(f"pool size {m} does not fit in u8")
            if m < UNEXPECTED_FLOOR:
                raise AssertionError(f"pool size {m} smaller than floor")
            rec = np.empty(m, dtype=_REC_DTYPE)
            rec["cid"] = pool
            rec["rt"] = r_text
            rec["rc"] = r_click
            floor_bytes = floor_pool_idx.astype(np.uint8).tobytes()
            blob = struct.pack("<B", m) + rec.tobytes() + floor_bytes
            blobs.append(blob)
            offsets.append(offsets[-1] + len(blob))

        shard_path = POOLS_DIR / f"shard_{shard_idx:04d}.bin"
        with shard_path.open("wb") as f:
            f.write(header)
            f.write(np.asarray(offsets, dtype="<u4").tobytes())
            for blob in blobs:
                f.write(blob)

        now = time.time()
        if now - last_report >= 10 or shard_idx == num_shards - 1:
            elapsed = now - t0
            frac = (shard_idx + 1) / num_shards
            eta = elapsed / frac - elapsed if frac > 0 else 0.0
            print(
                f"  shard {shard_idx + 1}/{num_shards} "
                f"({100 * frac:.1f}%) elapsed {elapsed:.0f}s eta {eta:.0f}s"
            )
            last_report = now

    # Size report.
    totals: dict[str, int] = {}
    grand = 0
    for p in sorted(DATA_DIR.rglob("*")):
        if p.is_file():
            sz = p.stat().st_size
            grand += sz
            key = p.parent.name if p.parent != DATA_DIR else "(root)"
            totals[key] = totals.get(key, 0) + sz

    print(f"\nTotal site/data size: {grand / 1e6:.2f} MB ({grand} bytes)")
    print("By folder:")
    for k, v in sorted(totals.items(), key=lambda kv: -kv[1]):
        print(f"  {k:12s} {v / 1e6:7.2f} MB")


if __name__ == "__main__":
    main()
