"""FastAPI backend for the White Space front end.

Run from the project root:

    uv run uvicorn white_space.api:app --port 8000

On startup it loads both embedding caches, the fine-tuned encoder and the
article intros into memory; endpoints only do cheap lookups so clicks in
the browser feel instant.

Endpoints:
    GET  /api/search?q=            autocomplete titles ordered by
                                   exact / prefix / popularity
    GET  /api/blindspot?title=     top-10 under each model, labelled, with
                                   true ranks across all ~100k articles
                                   and the article's intro
    POST /api/whitespace           body: {"folder": "..."}; pooled
                                   suggestions from markdown notes
    GET  /api/hitrates             not_reverse_in_train hit rates per label
    GET  /                         serves web/index.html
    /static/*, /app.js, /style.css, /vendor/* are served from web/.
"""

from __future__ import annotations

import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from white_space.evaluate import surprise_scores
from white_space.recommend import (
    K,
    curiosity_rerank,
    label_recommendations,
    pool_suggestions,
    rank_against_source,
    rank_table,
    search_titles,
)

log = logging.getLogger("white_space.api")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EMBEDDINGS_DIR = PROCESSED_DIR / "embeddings"
SEMANTIC_EMB_PATH = EMBEDDINGS_DIR / "BAAI__bge-small-en-v1.5.npz"
BEHAVIORAL_EMB_PATH = EMBEDDINGS_DIR / "bge_small_finetuned.npz"
MODEL_DIR = PROJECT_ROOT / "models" / "bge-small-clicks"
ARTICLE_TEXT_PATH = PROCESSED_DIR / "article_text.parquet"
TRAIN_PATH = PROCESSED_DIR / "train.parquet"
RESULTS_DIR = PROJECT_ROOT / "results"
DISAGREEMENT_PATH = RESULTS_DIR / "disagreement.csv"
WEB_DIR = PROJECT_ROOT / "web"


def display(title: str) -> str:
    return title.replace("_", " ")


def _coverage_pattern(display_title: str) -> re.Pattern:
    """Whole-phrase, case-insensitive matcher for a Wikipedia title.

    The parenthetical disambiguator (e.g. '(Miles Davis album)') is dropped
    before matching, so a note that mentions 'Kind of Blue' counts as
    covering 'Kind of Blue (Miles Davis album)'. Using \\b word boundaries
    prevents 'Jazz' from matching 'Jazzman'."""
    core = _title_core(display_title)
    return re.compile(r"\b" + re.escape(core) + r"\b", re.IGNORECASE)


def _title_core(display_title: str) -> str:
    """Display title with parenthetical disambiguator stripped. Kept separate
    so the near-dup and wiki-link checks can share the same normalisation."""
    core = re.sub(r"\s*\([^)]*\)\s*$", "", display_title).strip()
    return core or display_title.strip()


# Matches Obsidian/MediaWiki [[target]] and [[target|display]] links. The
# alt-text after | is discarded — the target is what names the concept.
_WIKI_LINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")


def _extract_wiki_links(text: str) -> list[str]:
    """Normalised [[wiki link]] targets in a note: underscores to spaces,
    whitespace collapsed, lowercased."""
    out: list[str] = []
    for m in _WIKI_LINK_RE.finditer(text):
        tgt = m.group(1).strip().replace("_", " ")
        tgt = re.sub(r"\s+", " ", tgt).lower()
        if tgt:
            out.append(tgt)
    return out


# One shared mutable namespace for everything we load at startup. Using
# plain attributes on an object keeps the typed signatures below readable.
class State:
    titles: list[str]
    title_to_idx: dict[str, int]
    sem_emb: np.ndarray
    beh_emb: np.ndarray
    model: Any
    intros: dict[str, str]
    popularity: dict[str, int]
    hit_rates: dict[str, float]
    surprise: np.ndarray  # -log2 popularity per article, for novelty scoring


S = State()


def _load_everything() -> None:
    missing = [
        p for p in (SEMANTIC_EMB_PATH, BEHAVIORAL_EMB_PATH, MODEL_DIR, ARTICLE_TEXT_PATH, TRAIN_PATH)
        if not p.exists()
    ]
    if missing:
        raise RuntimeError(
            "Missing required files: "
            + ", ".join(str(p.relative_to(PROJECT_ROOT)) for p in missing)
        )

    log.info("Loading embedding caches...")
    sem = np.load(SEMANTIC_EMB_PATH, allow_pickle=False)
    beh = np.load(BEHAVIORAL_EMB_PATH, allow_pickle=False)
    sem_titles = sem["titles"].tolist()
    beh_titles = beh["titles"].tolist()
    if sem_titles != beh_titles:
        raise RuntimeError(
            "Semantic and behavioural embedding caches have different title "
            "lists; re-run run_baselines.py and train.py so they share the "
            "same article set."
        )
    S.titles = sem_titles
    S.title_to_idx = {t: i for i, t in enumerate(S.titles)}
    S.sem_emb = sem["embeddings"]
    S.beh_emb = beh["embeddings"]
    log.info("Loaded %d articles x %d dims", S.beh_emb.shape[0], S.beh_emb.shape[1])

    log.info("Loading fine-tuned model...")
    from sentence_transformers import SentenceTransformer
    S.model = SentenceTransformer(str(MODEL_DIR), device="cpu")

    log.info("Loading article intros...")
    text_df = pd.read_parquet(ARTICLE_TEXT_PATH)
    S.intros = dict(zip(text_df["title"], text_df["text"]))

    log.info("Loading train popularity...")
    train = pd.read_parquet(TRAIN_PATH, columns=["curr", "n"])
    S.popularity = train.groupby("curr")["n"].sum().to_dict()
    S.surprise = surprise_scores(train, S.titles).to_numpy()

    if DISAGREEMENT_PATH.exists():
        df = pd.read_csv(DISAGREEMENT_PATH)
        hard = df[df["group"] == "not_reverse_in_train"].set_index("label")
        S.hit_rates = hard["fraction_real"].to_dict()
    else:
        S.hit_rates = {}
    log.info("Ready.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_everything()
    yield


app = FastAPI(title="White Space", lifespan=lifespan)


@app.get("/api/hitrates")
def hitrates() -> dict[str, Any]:
    return {
        "hit_rates": S.hit_rates,
        "note": (
            "Hit rates come from results/disagreement.csv on the "
            "not_reverse_in_train split and are lower bounds — validation "
            "only lists a few clicks per source, so good recommendations "
            "people did not happen to click there still count as misses."
        ),
    }


@app.get("/api/results")
def results() -> dict[str, Any]:
    """Everything the Model Lab view needs: available CSV tables, figure
    filenames, and the three headline percentages."""
    # Model Lab draws the training-loss curve natively in SVG, so it
    # needs the per-step rows. The CSV is about 4,000 rows / ~60 KB,
    # which is fine to ship in the single /api/results payload.
    csvs: list[dict[str, Any]] = []
    for csv in sorted(RESULTS_DIR.glob("*.csv")):
        try:
            df = pd.read_csv(csv)
        except Exception:
            continue
        csvs.append({
            "name": csv.name,
            "columns": df.columns.tolist(),
            "rows": df.to_dict(orient="records"),
        })
    figures = []
    figures_dir = RESULTS_DIR / "figures"
    if figures_dir.exists():
        for png in sorted(figures_dir.glob("*.png")):
            figures.append({"name": png.name, "url": f"/results/figures/{png.name}"})
    return {
        "hit_rates": S.hit_rates,
        "csvs": csvs,
        "figures": figures,
    }


@app.get("/api/search")
def search(q: str = Query("", min_length=0), limit: int = Query(20, ge=1, le=50)):
    matches = search_titles(S.titles, S.popularity, q, limit)
    return {
        "query": q,
        "matches": [{"title": t, "display": display(t)} for t in matches],
    }


def _intro(title: str) -> str:
    return S.intros.get(title, "")


def _two_sentences(text: str) -> str:
    """First two sentences of an intro, for the side panel."""
    if not text:
        return ""
    parts = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=2)
    return " ".join(parts[:2]).strip()


@app.get("/api/blindspot")
def blindspot(
    title: str,
    curiosity: float = Query(0.5, ge=0.0, le=1.0),
):
    """Top recommendations for one article, with per-rec labels and the
    two models' true ranks across all ~100k candidates.

    `curiosity` moves on [0, 1]: 0 Familiar (text only), 0.5 Balanced
    (click-trained only, default), 1 Unexpected (click-trained with
    discovery + novelty bonuses, restricted to the click-trained top 30).
    The Shared / Discovery / Text match label for each article is
    always derived from the two models' fixed top 10, independent of the
    slider — the slider only decides which candidates make the cut."""
    si = S.title_to_idx.get(title)
    if si is None:
        raise HTTPException(status_code=404, detail=f"Unknown article: {title}")

    beh_top_idx, beh_ranks = rank_against_source(S.beh_emb, si, K)
    sem_top_idx, sem_ranks = rank_against_source(S.sem_emb, si, K)
    beh_top = [S.titles[j] for j in beh_top_idx]
    sem_top = [S.titles[j] for j in sem_top_idx]
    beh_set, sem_set = set(beh_top), set(sem_top)

    picks = curiosity_rerank(S.beh_emb, S.sem_emb, S.surprise, si, curiosity, k=K)
    ordered = [S.titles[j] for j in picks]

    # Labels are fixed by the two models' top 10, regardless of slider.
    # An article that the slider surfaced from the pool but which sits in
    # neither top 10 defaults to Discovery (pool is biased behavioural).
    labels: dict[str, str] = {}
    for t in ordered:
        in_b = t in beh_set
        in_s = t in sem_set
        labels[t] = (
            "both" if in_b and in_s
            else "behavioral only" if in_b
            else "semantic only" if in_s
            else "behavioral only"
        )
    union = ordered
    beh_rank_map = {r: int(beh_ranks[S.title_to_idx[r]]) for r in union}
    sem_rank_map = {r: int(sem_ranks[S.title_to_idx[r]]) for r in union}
    rows = rank_table(union, beh_rank_map, sem_rank_map)
    # Preserve the curiosity ordering rather than the rank-diff sort.
    order_map = {t: i for i, t in enumerate(union)}
    rows.sort(key=lambda r: order_map[r["article"]])

    src_vec = S.beh_emb[si]
    recommendations = []
    for row in rows:
        article = row["article"]
        lab = labels[article]
        ai = S.title_to_idx[article]
        beh_sim = float(src_vec @ S.beh_emb[ai])
        recommendations.append({
            "title": article,
            "display": display(article),
            "label": lab,
            "behavioral_rank": row["behavioral_rank"],
            "semantic_rank": row["semantic_rank"],
            "rank_difference": row["rank_difference"],
            "behavioral_sim": round(beh_sim, 4),
            "intro": _two_sentences(_intro(article)),
        })

    intro_text = _intro(title)
    return {
        "source": {
            "title": title,
            "display": display(title),
            "intro": intro_text,
            "intro_short": _two_sentences(intro_text),
        },
        "curiosity": curiosity,
        "recommendations": recommendations,
    }


class WhitespaceRequest(BaseModel):
    folder: str
    hide_covered: bool = True
    top_n: int = 15
    k_per_note: int = 15


@app.post("/api/whitespace")
def whitespace(req: WhitespaceRequest):
    folder = Path(req.folder).expanduser()
    if not folder.exists() or not folder.is_dir():
        raise HTTPException(status_code=400, detail=f"Folder does not exist: {folder}")
    note_paths = sorted(folder.glob("*.md"))
    if not note_paths:
        raise HTTPException(status_code=400, detail=f"No .md files in {folder}")

    note_titles = [p.stem.replace("-", " ").replace("_", " ") for p in note_paths]
    note_texts = [p.read_text(encoding="utf-8") for p in note_paths]

    note_emb = S.model.encode(
        note_texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)

    beh_pool = pool_suggestions(
        note_emb, note_titles, S.beh_emb, S.titles, k_per_note=req.k_per_note,
    )
    sem_pool = pool_suggestions(
        note_emb, note_titles, S.sem_emb, S.titles, k_per_note=req.k_per_note,
    )

    # Treat a topic as covered when (a) its title appears in any note's
    # text as a whole phrase, case-insensitive; (b) any note's filename is
    # a substring of the topic's title — the "near-duplicate" rule, so
    # "John Coltrane discography" is hidden when a note is called
    # "john coltrane"; or (c) any note's [[wiki link]] target matches the
    # topic's title. Wiki links are explicit author statements that the
    # topic is already in view, so they count as mentions even when the
    # bracketed form would slip past the whole-phrase regex (e.g.
    # `[[Memory_Consolidation]]`).
    haystacks = note_texts  # already read above
    note_title_cores = [nt.strip().lower() for nt in note_titles]
    note_title_cores = [c for c in note_title_cores if c]
    wiki_link_targets: set[str] = set()
    for text in note_texts:
        wiki_link_targets.update(_extract_wiki_links(text))

    kept = []
    for article, entry in beh_pool.items():
        disp = display(article)
        pat = _coverage_pattern(disp)
        covered = any(pat.search(h) for h in haystacks)
        disp_lower = disp.lower()
        near_dup = any(c in disp_lower for c in note_title_cores)
        wiki_hit = _title_core(disp).lower() in wiki_link_targets
        if (covered or near_dup or wiki_hit) and req.hide_covered:
            continue
        in_sem = article in sem_pool
        label = "both" if in_sem else "behavioral only"
        kept.append({
            "article": article,
            "display": disp,
            "votes": entry.votes,
            "best_cosine": round(entry.best_score, 3),
            "notes": entry.notes,
            "baseline_also": in_sem,
            "covered": covered or near_dup or wiki_hit,
            "label": label,
            "intro": _two_sentences(_intro(article)),
        })

    kept.sort(key=lambda t: (-t["votes"], -t["best_cosine"]))
    return {
        "folder": str(folder),
        "notes": [{"name": n, "path": str(p)} for n, p in zip(note_titles, note_paths)],
        "suggestions": kept[: req.top_n],
    }


class SaveNoteRequest(BaseModel):
    folder: str
    article: str
    notes: list[str]


@app.post("/api/save_note")
def save_note(req: SaveNoteRequest):
    folder = Path(req.folder).expanduser()
    if not folder.exists() or not folder.is_dir():
        raise HTTPException(status_code=400, detail=f"Folder does not exist: {folder}")
    if req.article not in S.title_to_idx:
        raise HTTPException(status_code=404, detail=f"Unknown article: {req.article}")

    intro = _intro(req.article) or (
        "_No intro text is cached for this article. Run "
        "scripts/fetch_text.py to pull intros from Wikipedia._"
    )
    links = "\n".join(f"- [[{n}]]" for n in req.notes)
    body = (
        f"# {display(req.article)}\n\n"
        f"{intro}\n\n"
        f"## Suggested by\n{links}\n"
    )
    out = folder / f"{req.article}.md"
    out.write_text(body, encoding="utf-8")
    return {"path": str(out)}


# Routes above take precedence; the static mount handles everything else,
# so unknown URLs fall through to 404 on the mount rather than hijacking
# /api/*.
app.mount("/vendor", StaticFiles(directory=WEB_DIR / "vendor"), name="vendor")
app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")


# Prevent dev caching so a plain reload always shows the latest front-end
# files without a hard refresh. Safe for dev; strip these headers in prod.
_NO_CACHE = {"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"}


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html", headers=_NO_CACHE)


@app.get("/app.js")
def app_js():
    return FileResponse(
        WEB_DIR / "app.js", media_type="application/javascript", headers=_NO_CACHE,
    )


@app.get("/style.css")
def style_css():
    return FileResponse(
        WEB_DIR / "style.css", media_type="text/css", headers=_NO_CACHE,
    )
