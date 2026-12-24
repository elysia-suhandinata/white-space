# white space.

Two Wikipedia recommenders, side by side. One scores articles by text
similarity on their intros; the other is a BGE encoder I fine-tuned on
the November 2026 Wikipedia clickstream, so it scores them by how
readers actually move from one article to the next. The web app lets
you compare the two models as a growing map of articles, slide a
"curiosity" dial between them and pool suggestions across a folder of
markdown notes.

## The app

Three views share one page:

- **Explore** — start from one topic and grow a map comparing the two
  models.
- **My notes** — related topics a folder of markdown notes does not
  mention.
- **Model Lab** — the experimental results.

![explore view](docs/explore.png)

## Headline results

Held-out **test** split, `not_reverse_in_train` pairs — the stricter
subset: every pair whose reverse edge is *not* already in train. The
validation split (`results/baselines.csv`, `results/finetuned.csv`)
matches these numbers within 0.006 of absolute NDCG@10 on every row.

| method | Recall@10 | NDCG@10 | novelty |
|---|---:|---:|---:|
| popularity | 0.000 | 0.000 | 10.28 |
| co_target | 0.098 | 0.147 | 16.05 |
| co_target (weighted) | 0.123 | 0.188 | 16.47 |
| tf-idf | 0.105 | 0.186 | 17.24 |
| all-MiniLM-L6-v2 | 0.081 | 0.163 | 17.37 |
| all-mpnet-base-v2 | 0.083 | 0.164 | 17.39 |
| BAAI/bge-small-en-v1.5 | 0.093 | 0.180 | 17.17 |
| **bge_small_finetuned** | **0.123** | **0.226** | **17.52** |

Reverse clicks is omitted because it scores zero on this subset by
construction.

![relevance vs novelty](results/figures/relevance_novelty_test.png)

Where the two models agreed, the pick was a real reader click **35.3%**
of the time on test. Where only the click-trained model picked, it was
a real click **14.5%** of the time — about **2× the 7.0%** share of
picks only the text-similarity model made. These percentages are a
lower bound on the real hit rate; the test split lists only a handful
of clicks per source, so good recommendations people did not happen to
click there still count as misses. (Validation: 35.6% / 14.5% / 7.4%
on the same labels.)

![training loss](results/figures/train_loss.png)

## Quick start (fresh checkout)

```bash
git clone https://github.com/elysia-suhandinata/white-space.git
cd white-space
uv sync
uv run scripts/fetch_artifacts.py          # 643 MB download
uv run uvicorn white_space.api:app         # serves on http://127.0.0.1:8000
```

`fetch_artifacts.py` pulls the prebuilt bundle from
`https://github.com/elysia-suhandinata/white-space/releases/tag/data-v1`:
the fine-tuned encoder, both embedding caches the app needs, the three
processed splits and the article text file. Nothing is trained and
nothing is re-embedded. The archive is 643 MB; your wallclock for the
quick start depends on your network.

The front end is served at `/` from the same uvicorn process; open
`http://127.0.0.1:8000` in a browser.

## Reproduce everything from scratch

```bash
git clone https://github.com/elysia-suhandinata/white-space.git
cd white-space
uv sync

# 1. The raw monthly clickstream (441 MB gzipped download; summarising
#    takes a few minutes on a modern laptop).
uv run scripts/download_data.py

# 2. Build train / validation / test splits from the clickstream
#    (a couple of minutes on a modern laptop).
uv run scripts/build_dataset.py

# 3. Scrape article intros from Wikipedia for every article in the
#    dataset. My run took roughly 2 hours at ~700-870 titles/min via
#    batched MediaWiki extracts requests. Resumable. Wikipedia asks
#    for a contact address in the User-Agent, so pass --contact.
uv run scripts/fetch_text.py --contact you@example.com

# 4. All eight baselines on the chosen split. The click-only and
#    tf-idf steps are fast; the dominant cost is computing sentence
#    embeddings for 100k article intros on CPU. On this project's run
#    MiniLM took ~14 minutes and BGE-small took ~46 minutes;
#    MPNet's wallclock was not recorded. Embeddings are cached to
#    data/processed/embeddings/ and reused by --split test.
uv run scripts/run_baselines.py
uv run scripts/run_baselines.py --split test

# 5. Fine-tune the BGE encoder on click pairs. Measured only on a
#    Colab T4: 3,907 steps in 7,084 seconds (~2 hours). The Mac GPU
#    could not be used — nn.Linear crashes on MPS with torch 2.15 on
#    macOS 14.5 — so a laptop run falls back to CPU, which has not
#    been measured end-to-end here.
uv run scripts/train.py

# 6. Compare the click-trained model to the semantic baseline on the
#    chosen split.
uv run scripts/disagreement.py
uv run scripts/disagreement.py --split test

# 7. Score the curiosity slider at five positions. On this project's
#    run each slider position took about 63-65 seconds on validation
#    using cached embeddings.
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

- Wulczyn, E. & Taraborelli, D. *Wikipedia Clickstream*. figshare, 2015.
  <https://doi.org/10.6084/m9.figshare.1305770>.
- Xiao, S., Liu, Z., Zhang, P. & Muennighoff, N. *C-Pack: Packaged
  Resources To Advance General Chinese Embedding*. arXiv:2309.07597,
  2023.
- Reimers, N. & Gurevych, I. *Sentence-BERT: Sentence Embeddings using
  Siamese BERT-Networks*. EMNLP 2019.
  arXiv:1908.10084.

## Licence

Code is MIT (see `LICENSE`). Wikipedia-derived text in the data archive
is used under CC BY-SA 4.0, with attribution to its Wikipedia authors.
