# white space.

Two Wikipedia recommenders, side by side. One scores articles by text
similarity on their intros; the other is a BGE encoder we fine-tuned on
the November 2026 Wikipedia clickstream, so it scores them by how
readers actually move from one article to the next. The web app lets
you compare the two models as a growing map of articles, slide a
"curiosity" dial between them and pool suggestions across a folder of
markdown notes.

## Headline results

Full validation split, `not_reverse_in_train` pairs (the honest subset —
every pair whose reverse edge is *not* already in train):

| method | Recall@10 | NDCG@10 | novelty |
|---|---:|---:|---:|
| popularity | 0.000 | 0.000 | 10.28 |
| co_target | 0.098 | 0.142 | 16.05 |
| co_target (weighted) | 0.123 | 0.184 | 16.46 |
| tf-idf | 0.101 | 0.185 | 17.23 |
| all-MiniLM-L6-v2 | 0.083 | 0.163 | 17.36 |
| all-mpnet-base-v2 | 0.082 | 0.163 | 17.39 |
| BAAI/bge-small-en-v1.5 | 0.094 | 0.180 | 17.17 |
| **bge_small_finetuned** | **0.124** | **0.225** | 17.53 |

Test split matches validation within ~0.001 (see
`results/test_*.csv`).

![relevance vs novelty](results/figures/relevance_novelty.png)

Where the two models agree, the pick is a real reader click **36%** of
the time on validation. Where only the click-trained model picks, it is
a real click **14.5%** of the time — about **2× the 7.4%** of picks
only the text-similarity model makes. These percentages are a lower
bound on the real hit rate; validation lists only a handful of clicks
per source, so good recommendations people did not happen to click
there still count as misses.

![training loss](results/figures/train_loss.png)

## Quick start (fresh checkout)

```bash
git clone https://github.com/elysia-suhandinata/white-space.git
cd white-space
uv sync
uv run scripts/fetch_artifacts.py          # ~640 MB download
uv run uvicorn white_space.api:app         # serves on http://127.0.0.1:8000
```

`fetch_artifacts.py` pulls the prebuilt bundle from
`https://github.com/elysia-suhandinata/white-space/releases/tag/data-v1`:
the fine-tuned encoder, both embedding caches the app needs, the four
processed parquet splits and the Wikipedia intros. Nothing is trained
and nothing is re-embedded. The download is about 640 MB; unpacking
takes a few seconds. Expect the whole quick start to take 2 – 10
minutes depending on your network.

The front end is served at `/` from the same uvicorn process; open
`http://127.0.0.1:8000` in a browser.

## Reproduce everything from scratch

```bash
git clone https://github.com/elysia-suhandinata/white-space.git
cd white-space
uv sync

# 1. The raw monthly clickstream (~1 GB download, ~10 min to summarise).
uv run scripts/download_data.py

# 2. Build train / validation / test splits from the clickstream
#    (~1 min on a modern laptop).
uv run scripts/build_dataset.py

# 3. Scrape article intros from Wikipedia for every article in the
#    dataset (~6 – 8 hours, polite 1-req/sec; resumable).
uv run scripts/fetch_text.py

# 4. All eight baselines on validation (~20 min on CPU; caches
#    sentence-model embeddings to data/processed/embeddings/).
uv run scripts/run_baselines.py
uv run scripts/run_baselines.py --split test       # ~20 min

# 5. Fine-tune the BGE encoder on click pairs.
#    ~2 hours on an A100, ~12 hours on an M-series Mac,
#    ~2 hours on a Colab T4.
uv run scripts/train.py

# 6. Compare the click-trained model to the semantic baseline
#    (~2 min each).
uv run scripts/disagreement.py
uv run scripts/disagreement.py --split test

# 7. Score the curiosity slider at five positions (~5 min each).
uv run scripts/slider_eval.py
uv run scripts/slider_eval.py --split test
```

All results are written to `results/`. Figures go to `results/figures/`.

## Serving the app

```bash
uv run uvicorn white_space.api:app --port 8000
# open http://127.0.0.1:8000
```

The FastAPI app loads both embedding caches, the fine-tuned encoder,
the article intros and the train popularity once at startup; every
endpoint is a cheap lookup.

### What you need vs what the archive contains

| file | size | needed to run the app? | source |
|---|---:|:---:|---|
| `models/bge-small-clicks/` | 128 MB | yes | `scripts/train.py` or archive |
| `data/processed/embeddings/BAAI__bge-small-en-v1.5.npz` | 181 MB | yes | `scripts/run_baselines.py` or archive |
| `data/processed/embeddings/bge_small_finetuned.npz` | 181 MB | yes | `scripts/train.py` or archive |
| `data/processed/article_text.parquet` | 72 MB | yes (for intros) | `scripts/fetch_text.py` or archive |
| `data/processed/{train,validation,test}.parquet` | 6 – 68 MB | yes (train is the popularity source) | `scripts/build_dataset.py` or archive |

`data/` and `models/` are git-ignored. The archive restores all of the
above so a fresh checkout can run the app immediately.

## Repository layout

```
app/                Streamlit fallback demo (see commit 0c976d6)
docs/DESIGN.md      Frontend design specification (source of truth)
examples/vault/     Sample "evolution of jazz" markdown vault
results/            All experimental CSVs and figures
scripts/            Data pipeline + training + evaluation entry points
src/white_space/    Library: api.py, recommend.py, evaluate.py, loss.py
web/                Vanilla-JS / D3 front end served by FastAPI
```

## Data sources

- **English Wikipedia clickstream**, November 2026 release, from
  <https://dumps.wikimedia.org/other/clickstream/>. Terms of use:
  <https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use>.
- **Article intros**, scraped through the MediaWiki `extracts` API with
  a polite 1-request-per-second cadence
  (<https://en.wikipedia.org/w/api.php>). Text is used under
  CC BY-SA 4.0.
- **Pretrained encoders** compared as baselines, loaded via
  `sentence-transformers`:
  - BAAI/bge-small-en-v1.5
  - sentence-transformers/all-MiniLM-L6-v2
  - sentence-transformers/all-mpnet-base-v2
- **BAAI/bge-small-en-v1.5** is also the base model for the fine-tune
  described in this project.

## Citations

- Wulczyn, E. & Taraborelli, D. *Wikipedia Clickstream*. figshare, 2017.
  <https://doi.org/10.6084/m9.figshare.1305770>.
- Xiao, S., Liu, Z., Zhang, P. & Muennighoff, N. *C-Pack: Packaged
  Resources To Advance General Chinese Embedding*. arXiv:2309.07597,
  2023.
- Reimers, N. & Gurevych, I. *Sentence-BERT: Sentence Embeddings using
  Siamese BERT-Networks*. EMNLP 2019.
  arXiv:1908.10084.

## Licence

Code is MIT (see `LICENSE`). Trained model weights and Wikipedia-derived
text in the data archive inherit the upstream Wikipedia / Wikimedia
licences (CC BY-SA 4.0).
