# White Space

White Space is a knowledge discovery app that compares two ways of recommending related Wikipedia articles: by how similar their text is, and by how readers actually move between them.

It tests whether fine-tuning a text embedding model on Wikipedia clickstream data can find connections that text-similarity models overlook. The idea came from [SmallUniverse](https://smalluniverse.io/), a browser game about connecting seemingly unrelated topics.

**[Try the live demo](https://elysia-suhandinata.github.io/white-space/)**

![White Space Explore interface](docs/explore.png)

## What it does

- **Explore:** An interactive graph of related articles, labelled by which model recommended them. A curiosity slider shifts the ranking from familiar to unexpected.
- **My Notes:** Suggests related topics that a folder of Markdown notes (including an Obsidian vault) does not mention. Two example collections are included.
- **Model Lab:** The experimental results and training methodology.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/elysia-suhandinata/white-space.git
cd white-space

uv sync
uv run scripts/fetch_artifacts.py
uv run uvicorn white_space.api:app
```

Open http://127.0.0.1:8000.

`fetch_artifacts.py` downloads about 643 MB of processed data, model weights and cached embeddings from the [data release](https://github.com/elysia-suhandinata/white-space/releases/tag/data-v1). No training is needed to run the app.

## Results

The fine-tuned model was compared with eight baselines on a held-out test set. The table uses the stricter subset, which excludes pairs whose reverse connection appeared in training.

| Model | Recall@10 | NDCG@10 | Novelty | Coverage |
|---|---:|---:|---:|---:|
| Popularity | 0.0002 | 0.0002 | 10.28 | 0.01% |
| Reverse clicks | 0.0000 | 0.0000 | — | 0.0% |
| Co-target | 0.0980 | 0.1474 | 16.05 | 37.4% |
| Weighted co-target | **0.1230** | 0.1883 | 16.47 | 43.4% |
| TF-IDF | 0.1048 | 0.1862 | 17.24 | 37.0% |
| MiniLM | 0.0813 | 0.1632 | 17.37 | 45.5% |
| MPNet | 0.0829 | 0.1635 | 17.39 | **45.8%** |
| Original BGE-small | 0.0932 | 0.1800 | 17.17 | 41.9% |
| **Fine-tuned BGE-small** | 0.1226 | **0.2258** | **17.52** | 43.1% |

Fine-tuning improved Recall@10 by 31% and NDCG@10 by 25% over the original BGE-small. Reverse clicks scores zero here by construction, because it can only recommend articles whose reversed pair appeared in training.

Where the two BGE-small models disagreed, recommendations made only by the fine-tuned model matched observed reader clicks about twice as often:

| Recommended by | Matched observed clicks |
|---|---:|
| Both models | 35.3% |
| Fine-tuned model only | 14.5% |
| Original model only | 7.0% |

![Relevance and novelty](results/figures/relevance_novelty_test.png)

The Balanced slider setting gave the highest NDCG@10. Moving toward Unexpected raised novelty and lowered agreement with reader behavior.

## How it was built

**Data.** The November 2026 English Wikipedia Clickstream: about 2.8 million article-to-article pairs across 99,992 articles, split 80/10/10 by source article so that test sources' outgoing clicks are never seen in training.

**Model.** BGE-small-en-v1.5 fine-tuned in PyTorch with a contrastive objective on 500,000 sampled pairs (one epoch, batch size 128, AdamW at 2e-5), taking about two hours on a Colab T4 GPU. Full settings are in `scripts/train.py`.

**Tooling.** Implementation was carried out with Claude Code under the working rules in `CLAUDE.md`.

## Reproducing the experiments

After the `uv sync` step above:

```bash
# 1. Data (441 MB download; fetching article text takes about 2 hours)
uv run scripts/download_data.py
uv run scripts/build_dataset.py
uv run scripts/fetch_text.py --contact you@example.com

# 2. Baselines (embeddings take 15 to 45 minutes per model on CPU)
uv run scripts/run_baselines.py --split test

# 3. Fine-tuning (about 2 hours on a T4 GPU)
uv run scripts/train.py

# 4. Model comparison and curiosity slider
uv run scripts/disagreement.py --split test
uv run scripts/slider_eval.py --split test
```

Results and figures are written to `results/`. Training on Apple's MPS backend failed with PyTorch 2.15 on macOS 14.5, so use a GPU runtime such as Colab for step 3.

## Repository structure

```text
app/                Streamlit fallback interface
docs/               Design specification and screenshots
examples/           Sample Markdown note collections (jazz, sleep)
results/            Experimental results and figures
scripts/            Data preparation, training and evaluation
src/white_space/    Model, recommendation logic, evaluation and API
web/                D3.js front end
CLAUDE.md           Working rules for the coding agent
```

## Limitations

Wikipedia clicks reflect existing hyperlinks and article popularity. These results show better prediction of reader behavior, not that the recommendations are more useful; that would need a user study.

## Data and references

- [Wikipedia Clickstream](https://dumps.wikimedia.org/other/clickstream/), November 2026 English release
- [MediaWiki API](https://en.wikipedia.org/w/api.php), for article introductions
- [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2)

Wulczyn, E., & Taraborelli, D. (2015). *Wikipedia Clickstream*. Figshare. https://doi.org/10.6084/m9.figshare.1305770

Xiao, S., Liu, Z., Zhang, P., Muennighoff, N., Lian, D., & Nie, J.-Y. (2023). *C-Pack: Packed Resources for General Chinese Embeddings*. https://arxiv.org/abs/2309.07597

Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. https://arxiv.org/abs/1908.10084

## License

Code is under the MIT License. Wikipedia-derived text is used under CC BY-SA 4.0.

Built by Elysia Suhandinata as an individual final project for Deep Learning and AI, Columbia University, Fall 2026.