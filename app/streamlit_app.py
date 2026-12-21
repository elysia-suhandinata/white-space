"""White Space demo app.

Three tabs:

    Blindspot    Compare top-10 recommendations for any Wikipedia article
                 under the semantic baseline and the behavioural
                 fine-tuned encoder. Clicking a recommended node makes it
                 the new centre.
    White Space  Pass a folder of markdown notes and see the Wikipedia
                 topics the notes do not already cover. A chosen topic
                 can be saved back to the folder as a new note.
    Results      The result tables and figures saved under results/.

Run with:

    uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_agraph import Config, Edge, Node, agraph

from white_space.recommend import (
    K,
    label_recommendations,
    rank_against_source,
    rank_table,
    whitespace_topics,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EMBEDDINGS_DIR = PROCESSED_DIR / "embeddings"
SEMANTIC_EMB = EMBEDDINGS_DIR / "BAAI__bge-small-en-v1.5.npz"
BEHAVIORAL_EMB = EMBEDDINGS_DIR / "bge_small_finetuned.npz"
MODEL_DIR = PROJECT_ROOT / "models" / "bge-small-clicks"
ARTICLE_TEXT = PROCESSED_DIR / "article_text.parquet"
TRAIN_PATH = PROCESSED_DIR / "train.parquet"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
DISAGREEMENT_CSV = RESULTS_DIR / "disagreement.csv"
SAMPLE_VAULT = PROJECT_ROOT / "examples" / "vault"


def display_title(title: str) -> str:
    """Wikipedia titles are stored underscore-joined; show them with spaces."""
    return title.replace("_", " ")

# Colour coding kept consistent with the figures: red for the fine-tuned
# behavioural model, blue for the semantic baseline, neutral grey for
# agreement and an off-white for the chosen source / the user's own notes.
COLOUR_SOURCE = "#f5f5f5"
COLOUR_BOTH = "#9a9a9a"
COLOUR_BEHAVIORAL = "#d62728"
COLOUR_SEMANTIC = "#1f77b4"
COLOUR_NOTE = "#f5f5f5"
COLOUR_TOPIC = "#d62728"

NODE_FONT = {"color": "#e6e6e6", "size": 14}
EDGE_COLOUR = {"color": "#555", "highlight": "#9a9a9a"}

REQUIRED_FILES = [
    (
        SEMANTIC_EMB,
        "re-create it with `uv run scripts/run_baselines.py`",
    ),
    (
        BEHAVIORAL_EMB,
        "re-create it with `uv run scripts/train.py` on a CUDA box",
    ),
    (
        MODEL_DIR,
        "re-create it with `uv run scripts/train.py` on a CUDA box",
    ),
]


@st.cache_resource(show_spinner="Loading embeddings...")
def load_pair_embeddings() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load the two embedding caches, checking their title lists line up."""
    sem = np.load(SEMANTIC_EMB, allow_pickle=False)
    beh = np.load(BEHAVIORAL_EMB, allow_pickle=False)
    sem_titles = sem["titles"].tolist()
    beh_titles = beh["titles"].tolist()
    if sem_titles != beh_titles:
        raise ValueError(
            "Semantic and behavioural embedding caches have different title "
            "lists; re-run the baseline and training scripts so they share "
            "the current article set."
        )
    return sem_titles, sem["embeddings"], beh["embeddings"]


@st.cache_resource(show_spinner="Loading fine-tuned model...")
def load_model():
    """The fine-tuned encoder, used only for embedding new note text.
    CPU keeps the app usable on machines where MPS crashes nn.Linear."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(MODEL_DIR), device="cpu")


@st.cache_data(show_spinner=False)
def load_article_text() -> pd.Series:
    if not ARTICLE_TEXT.exists():
        return pd.Series(dtype=object, name="text")
    return pd.read_parquet(ARTICLE_TEXT).set_index("title")["text"]


@st.cache_data(show_spinner="Loading popularity...")
def load_popularity() -> dict[str, int]:
    """Sum of incoming clicks per article in train, used to rank search
    matches so the article readers actually click to shows up first."""
    train = pd.read_parquet(TRAIN_PATH, columns=["curr", "n"])
    return train.groupby("curr")["n"].sum().to_dict()


@st.cache_data(show_spinner=False)
def load_disagreement_hit_rates() -> dict[str, float]:
    """Read fraction_real per label from results/disagreement.csv on the
    not_reverse_in_train subset, so the legend can tell the user how often
    each kind of recommendation turned out to be a real click."""
    if not DISAGREEMENT_CSV.exists():
        return {}
    df = pd.read_csv(DISAGREEMENT_CSV)
    hard = df[df["group"] == "not_reverse_in_train"].set_index("label")
    return hard["fraction_real"].to_dict()


def ensure_files() -> None:
    missing = [(p, how) for p, how in REQUIRED_FILES if not p.exists()]
    if not missing:
        return
    st.error("The app can't start — one or more required files are missing.")
    for path, how in missing:
        st.markdown(
            f"- `{path.relative_to(PROJECT_ROOT)}` — {how}"
        )
    st.stop()


def filter_articles(
    titles: list[str],
    popularity: dict[str, int],
    query: str,
    limit: int = 50,
) -> list[str]:
    """Up to `limit` titles whose spaced-out form matches the query.

    Exact matches come first, then prefix matches, then other substring
    matches. Each group is sorted by popularity (sum of incoming clicks in
    train) so the article people actually click to lands at the top.
    """
    if not query.strip():
        return []
    q = query.strip().lower()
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

    def by_pop(ts: list[str]) -> list[str]:
        return sorted(ts, key=lambda t: -popularity.get(t, 0))

    return (by_pop(exact) + by_pop(prefix) + by_pop(other))[:limit]


def blindspot_legend(hit_rates: dict[str, float]) -> None:
    """Explain the colours and show how often each kind of recommendation
    actually turned out to be a real click, read from disagreement.csv.
    Reported on the harder not_reverse_in_train subset."""
    def fmt(label: str) -> str:
        rate = hit_rates.get(label)
        return f" — {rate:.1%} of these were real clicks" if rate is not None else ""

    st.markdown(
        f"""
        <div style="font-size: 0.9rem; line-height: 1.55;">
        <span style="display:inline-block;width:0.8rem;height:0.8rem;background:{COLOUR_BOTH};
        border-radius:50%;margin-right:0.4rem;vertical-align:middle;"></span>
        <b>both</b>{fmt("both")}<br>
        <span style="display:inline-block;width:0.8rem;height:0.8rem;background:{COLOUR_BEHAVIORAL};
        border-radius:50%;margin-right:0.4rem;vertical-align:middle;"></span>
        <b>behavioral only</b> (fine-tuned){fmt("behavioral_only")}<br>
        <span style="display:inline-block;width:0.8rem;height:0.8rem;background:{COLOUR_SEMANTIC};
        border-radius:50%;margin-right:0.4rem;vertical-align:middle;"></span>
        <b>semantic only</b> (baseline){fmt("semantic_only")}
        </div>
        <div style="color:#8a8a8a;font-size:0.8rem;margin-top:0.4rem;">
        Hit rates come from results/disagreement.csv on the not_reverse_in_train
        split and are lower bounds — validation only lists a few clicks per
        source, so good recommendations people did not happen to click there
        still count as misses.
        </div>
        """,
        unsafe_allow_html=True,
    )


def blindspot_tab(
    titles: list[str],
    sem_emb: np.ndarray,
    beh_emb: np.ndarray,
    popularity: dict[str, int],
) -> None:
    st.subheader("Blindspot")
    st.caption(
        "Pick an article and see what each model recommends after it. Grey "
        "nodes are picks both models agree on; red are only in the "
        "fine-tuned top-10; blue are only in the baseline top-10."
    )

    default = "Miles_Davis" if "Miles_Davis" in titles else titles[0]
    if "current_article" not in st.session_state:
        st.session_state.current_article = default

    search_col, pick_col, btn_col = st.columns([3, 3, 1])
    with search_col:
        query = st.text_input(
            "Search for an article", "", placeholder="e.g. miles davis",
            key="blindspot_query",
        )
    matches = filter_articles(titles, popularity, query)
    with pick_col:
        picked = st.selectbox(
            "Match",
            matches,
            index=0 if matches else None,
            placeholder="(no match yet)",
            key="blindspot_pick",
            format_func=display_title,
        ) if matches else None
    with btn_col:
        st.text("")
        st.text("")
        go = st.button(
            "Centre",
            key="blindspot_go",
            disabled=not picked,
            use_container_width=True,
        )
    if picked and go:
        st.session_state.current_article = picked
        st.rerun()

    source = st.session_state.current_article
    title_to_idx = {t: i for i, t in enumerate(titles)}
    si = title_to_idx[source]
    # One argsort per model gives us both the top-10 and the full rank of
    # every article, so the rank table can show true ranks across all ~100k
    # candidates instead of just rank within each top-10.
    beh_top_idx, beh_ranks = rank_against_source(beh_emb, si, K)
    sem_top_idx, sem_ranks = rank_against_source(sem_emb, si, K)
    beh_top = [titles[j] for j in beh_top_idx]
    sem_top = [titles[j] for j in sem_top_idx]
    labels = label_recommendations(beh_top, sem_top)

    st.markdown(f"**Current article:** {display_title(source)}")

    nodes = [Node(
        id=source,
        label=display_title(source),
        color=COLOUR_SOURCE,
        size=28,
        font=NODE_FONT,
        borderWidth=2,
    )]
    for rec, lab in labels.items():
        colour = (
            COLOUR_BOTH if lab == "both"
            else COLOUR_BEHAVIORAL if lab == "behavioral only"
            else COLOUR_SEMANTIC
        )
        nodes.append(Node(
            id=rec,
            label=display_title(rec),
            color=colour,
            size=20,
            font=NODE_FONT,
        ))
    edges = [
        Edge(source=source, target=rec, color=EDGE_COLOUR)
        for rec in labels
    ]
    config = Config(
        width=1200,
        height=760,
        directed=False,
        physics=True,
        nodeHighlightBehavior=True,
        highlightColor="#ffffff",
        collapsible=False,
    )
    # Fill the full content column, not a fixed 1200px box.
    config.width = "100%"
    # Push nodes apart so labels can breathe. Defaults put nodes ~95px apart
    # with a weak repulsion; these are tuned so 10-20 wiki titles spread out
    # enough to read without overlapping.
    config.physics["barnesHut"] = {
        "gravitationalConstant": -9000,
        "centralGravity": 0.15,
        "springLength": 280,
        "springConstant": 0.025,
        "damping": 0.4,
        "avoidOverlap": 0.85,
    }
    clicked = agraph(nodes=nodes, edges=edges, config=config)
    if (
        clicked
        and isinstance(clicked, str)
        and clicked != source
        and clicked in title_to_idx
    ):
        st.session_state.current_article = clicked
        st.rerun()

    blindspot_legend(load_disagreement_hit_rates())

    st.markdown("**Rank table**")
    st.caption(
        "A large positive rank_difference means the click-trained model "
        "ranks the article far higher than text similarity does."
    )
    union_recs = list(labels.keys())
    beh_rank_map = {r: int(beh_ranks[title_to_idx[r]]) for r in union_recs}
    sem_rank_map = {r: int(sem_ranks[title_to_idx[r]]) for r in union_recs}
    table = pd.DataFrame(rank_table(union_recs, beh_rank_map, sem_rank_map))
    table["label"] = table["article"].map(labels)
    table["article"] = table["article"].map(display_title)
    table = table[[
        "article", "label", "behavioral_rank", "semantic_rank", "rank_difference",
    ]]
    st.dataframe(table, use_container_width=True, hide_index=True)


def whitespace_tab(
    titles: list[str], beh_emb: np.ndarray, model,
) -> None:
    st.subheader("White Space")
    st.caption(
        "Point at a folder of markdown notes and get Wikipedia topics the "
        "notes do not already cover but probably should."
    )

    vault_input = st.text_input(
        "Path to a folder of markdown notes",
        value=str(SAMPLE_VAULT),
        key="whitespace_vault",
    )
    vault = Path(vault_input).expanduser()
    if not vault.exists() or not vault.is_dir():
        st.error(f"Folder does not exist: `{vault}`")
        return
    notes = sorted(vault.glob("*.md"))
    if not notes:
        st.warning(f"No .md files found in `{vault}`.")
        return

    note_titles = [p.stem.replace("-", " ").replace("_", " ") for p in notes]
    note_texts = tuple(p.read_text(encoding="utf-8") for p in notes)
    st.markdown(f"Found **{len(notes)} notes** in `{vault}`.")

    note_emb = embed_notes(model, note_texts)
    topics = whitespace_topics(
        note_embeddings=note_emb,
        note_titles=note_titles,
        article_embeddings=beh_emb,
        article_titles=titles,
    )
    if not topics:
        st.info(
            "No new topics — the notes already seem to cover their nearby "
            "Wikipedia articles."
        )
        return

    nodes: list[Node] = []
    edges: list[Edge] = []
    for nt in note_titles:
        nodes.append(Node(
            id=f"note:{nt}", label=nt, color=COLOUR_NOTE, size=20,
            shape="box", font=NODE_FONT,
        ))
    for topic in topics:
        nodes.append(Node(
            id=f"topic:{topic.article}",
            label=topic.article.replace("_", " "),
            color=COLOUR_TOPIC, size=18, font=NODE_FONT,
        ))
        for nt in topic.notes:
            edges.append(Edge(
                source=f"note:{nt}", target=f"topic:{topic.article}",
                color=EDGE_COLOUR,
            ))
    config = Config(
        width=820, height=560, directed=False, physics=True,
        nodeHighlightBehavior=True, highlightColor="#ffffff",
    )
    agraph(nodes=nodes, edges=edges, config=config)

    st.markdown("**Suggested topics**")
    df = pd.DataFrame([
        {
            "article": t.article,
            "votes": t.votes,
            "best_cosine": round(t.best_score, 3),
            "from_notes": ", ".join(t.notes),
        }
        for t in topics
    ])
    st.dataframe(df, use_container_width=True, hide_index=True)

    pick_col, btn_col = st.columns([3, 1])
    with pick_col:
        pick = st.selectbox(
            "Save a topic as a new note",
            [t.article for t in topics],
            key="whitespace_save_pick",
        )
    with btn_col:
        st.text("")
        st.text("")
        save = st.button("Save note", key="whitespace_save_btn")
    if save and pick:
        save_topic_as_note(vault, pick, next(t for t in topics if t.article == pick))


@st.cache_data(show_spinner=False)
def embed_notes(_model, note_texts: tuple[str, ...]) -> np.ndarray:
    """L2-normalized note embeddings; cached by text content."""
    emb = _model.encode(
        list(note_texts),
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return emb.astype(np.float32)


def save_topic_as_note(vault: Path, article: str, topic) -> None:
    intro_series = load_article_text()
    intro = intro_series.get(article, "") if not intro_series.empty else ""
    if not intro:
        intro = (
            "_No intro text is cached for this article. Run "
            "`scripts/fetch_text.py` to pull intros from Wikipedia._"
        )
    slug = article.replace("/", "_")
    out_path = vault / f"{slug}.md"
    links = "\n".join(f"- [[{nt}]]" for nt in topic.notes)
    body = (
        f"# {article.replace('_', ' ')}\n\n"
        f"{intro}\n\n"
        f"## Suggested by\n{links}\n"
    )
    out_path.write_text(body, encoding="utf-8")
    st.success(f"Saved {out_path}")


def results_tab() -> None:
    st.subheader("Results")
    csvs = sorted(RESULTS_DIR.glob("*.csv"))
    if not csvs:
        st.info("No CSVs yet in results/.")
    for csv in csvs:
        st.markdown(f"**{csv.name}**")
        st.dataframe(
            pd.read_csv(csv), use_container_width=True, hide_index=True,
        )

    pngs = sorted(FIGURES_DIR.glob("*.png")) if FIGURES_DIR.exists() else []
    if pngs:
        st.markdown("### Figures")
    for png in pngs:
        st.markdown(f"**{png.name}**")
        st.image(str(png))


def main() -> None:
    st.set_page_config(page_title="White Space", layout="wide")
    ensure_files()

    titles, sem_emb, beh_emb = load_pair_embeddings()
    model = load_model()
    popularity = load_popularity()

    tab1, tab2, tab3 = st.tabs(["Blindspot", "White Space", "Results"])
    with tab1:
        blindspot_tab(titles, sem_emb, beh_emb, popularity)
    with tab2:
        whitespace_tab(titles, beh_emb, model)
    with tab3:
        results_tab()


if __name__ == "__main__":
    main()
