"""Export My notes results for the two example collections.

Runs the same logic as `/api/whitespace` offline against examples/vault
and examples/sleep, with `hide_covered` both on and off, and writes
each result as a JSON file under site/data/whitespace/. The fine-tuned
encoder is loaded once and reused across collections.

The curiosity slider does not affect this endpoint in the local app
(see src/white_space/api.py:whitespace), so one JSON per
(collection, hide_covered) is enough — the static front end reads the
same file for every slider position.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from white_space.recommend import pool_suggestions

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EMBEDDINGS_DIR = PROCESSED_DIR / "embeddings"
SEMANTIC_EMB_PATH = EMBEDDINGS_DIR / "BAAI__bge-small-en-v1.5.npz"
BEHAVIORAL_EMB_PATH = EMBEDDINGS_DIR / "bge_small_finetuned.npz"
MODEL_DIR = PROJECT_ROOT / "models" / "bge-small-clicks"
SITE_DIR = PROJECT_ROOT / "site"
WHITESPACE_DIR = SITE_DIR / "data" / "whitespace"

COLLECTIONS = {
    # key: folder path under the repo root
    "vault": "examples/vault",
    "sleep": "examples/sleep",
}

_WIKI_LINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")


def _extract_wiki_links(text: str) -> list[str]:
    out: list[str] = []
    for m in _WIKI_LINK_RE.finditer(text):
        tgt = m.group(1).strip().replace("_", " ")
        tgt = re.sub(r"\s+", " ", tgt).lower()
        if tgt:
            out.append(tgt)
    return out


def _title_core(disp: str) -> str:
    core = re.sub(r"\s*\([^)]*\)\s*$", "", disp).strip()
    return core or disp.strip()


def _coverage_pattern(disp: str) -> re.Pattern:
    core = _title_core(disp)
    return re.compile(r"\b" + re.escape(core) + r"\b", re.IGNORECASE)


def display(title: str) -> str:
    return title.replace("_", " ")


def main() -> None:
    WHITESPACE_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading embeddings...")
    sem = np.load(SEMANTIC_EMB_PATH, allow_pickle=False)
    beh = np.load(BEHAVIORAL_EMB_PATH, allow_pickle=False)
    titles = sem["titles"].tolist()
    if sem["titles"].tolist() != beh["titles"].tolist():
        raise SystemExit("semantic and behavioural caches disagree on titles")
    sem_emb = sem["embeddings"]
    beh_emb = beh["embeddings"]

    print("Loading fine-tuned encoder...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(MODEL_DIR), device="cpu")

    for key, folder_rel in COLLECTIONS.items():
        folder = PROJECT_ROOT / folder_rel
        note_paths = sorted(folder.glob("*.md"))
        if not note_paths:
            raise SystemExit(f"No .md files under {folder}")

        note_titles = [
            p.stem.replace("-", " ").replace("_", " ") for p in note_paths
        ]
        note_texts = [p.read_text(encoding="utf-8") for p in note_paths]
        note_emb = model.encode(
            note_texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

        beh_pool = pool_suggestions(
            note_emb, note_titles, beh_emb, titles, k_per_note=15,
        )
        sem_pool = pool_suggestions(
            note_emb, note_titles, sem_emb, titles, k_per_note=15,
        )

        note_title_cores = [c for c in (nt.strip().lower() for nt in note_titles) if c]
        wiki_link_targets: set[str] = set()
        for text in note_texts:
            wiki_link_targets.update(_extract_wiki_links(text))

        for hide_covered in (True, False):
            kept = []
            for article, entry in beh_pool.items():
                disp = display(article)
                pat = _coverage_pattern(disp)
                covered = any(pat.search(h) for h in note_texts)
                disp_lower = disp.lower()
                near_dup = any(c in disp_lower for c in note_title_cores)
                wiki_hit = _title_core(disp).lower() in wiki_link_targets
                is_covered = covered or near_dup or wiki_hit
                if is_covered and hide_covered:
                    continue
                in_sem = article in sem_pool
                kept.append({
                    "article": article,
                    "display": disp,
                    "votes": entry.votes,
                    "best_cosine": round(entry.best_score, 3),
                    "notes": entry.notes,
                    "baseline_also": in_sem,
                    "covered": is_covered,
                    "label": "both" if in_sem else "behavioral only",
                    # Intros are fetched lazily from Wikipedia on selection.
                    "intro": "",
                })
            kept.sort(key=lambda t: (-t["votes"], -t["best_cosine"]))
            top = kept[:15]
            payload = {
                "collection": key,
                "folder": folder_rel,
                "hide_covered": hide_covered,
                "notes": [{"name": n} for n in note_titles],
                "suggestions": top,
            }
            tag = "hide" if hide_covered else "all"
            out = WHITESPACE_DIR / f"{key}_{tag}.json"
            with out.open("w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
            print(
                f"  wrote {out.relative_to(PROJECT_ROOT)} "
                f"({len(top)} suggestions)"
            )

    total = sum(
        p.stat().st_size for p in WHITESPACE_DIR.iterdir() if p.is_file()
    )
    print(f"\nTotal whitespace JSON: {total / 1e3:.1f} KB")


if __name__ == "__main__":
    main()
