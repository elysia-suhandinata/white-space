# White Space

White Space is a knowledge discovery application that compares recommendations based on semantic similarity with those learned from human browsing behavior.

The project investigates whether fine-tuning a text embedding model on Wikipedia clickstream data can identify relationships that conventional text-similarity models overlook. It was inspired by [SmallUniverse](https://smalluniverse.io/), a browser game centered on connecting seemingly unrelated topics.

![White Space Explore interface](docs/explore.png)

## Application

White Space has three views:

- **Explore:** An interactive graph of related Wikipedia articles, categorized by which model recommended them. A curiosity slider adjusts the ranking between semantic similarity, behavioral similarity, and novelty.
- **My Notes:** Suggests related topics not already mentioned in a folder of Markdown notes, including Obsidian vaults.
- **Model Lab:** Presents the experimental results, model comparisons, and training methodology.

## Quick Start

### Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)

```bash
git clone https://github.com/elysia-suhandinata/white-space.git
cd white-space

uv sync
uv run scripts/fetch_artifacts.py
uv run uvicorn white_space.api:app
```

Open http://127.0.0.1:8000 in your browser.

The artifact download retrieves approximately 643 MB of processed data, trained model weights, and cached embeddings from the [GitHub release](https://github.com/elysia-suhandinata/white-space/releases/tag/data-v1).

No additional training is required to run the application.

## Methodology

### Dataset

The project uses the November 2026 English Wikipedia Clickstream dataset, which records aggregate navigation counts between Wikipedia articles.

After filtering and preprocessing, the dataset contains:

| Dataset characteristic | Value |
|---|---:|
| Article-to-article pairs | Approximately 2.8 million |
| Unique articles | 99,992 |
| Article introductions retrieved | 99,949 |
| Train/validation/test split | 80/10/10 |

The dataset is split by source article rather than by individual click pair to evaluate generalization to sources whose outgoing click history was withheld during training.

### Model

BGE-small-en-v1.5 was fine-tuned in PyTorch using contrastive learning. The training objective encourages higher similarity between article pairs connected by observed reader behavior.

| Training parameter | Value |
|---|---|
| Base model | BAAI/bge-small-en-v1.5 |
| Embedding dimensions | 384 |
| Sampled training pairs | 500,000 |
| Epochs | 1 |
| Batch size | 128 |
| Optimizer | AdamW |
| Learning rate | 2e-5 |
| Temperature | 0.05 |
| Maximum input length | 128 tokens |
| Hardware | Google Colab T4 GPU |
| Training time | Approximately 2 hours |

## Results

The fine-tuned model was evaluated against eight baselines using Recall@10, NDCG@10, novelty, and coverage.

The main results below use the stricter held-out test subset, which excludes observed pairs whose reverse connection appeared in training.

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

Fine-tuning improved Recall@10 by approximately 32% and NDCG@10 by 25% relative to the original BGE-small model. Compared with weighted co-target, the fine-tuned model achieved nearly identical recall and 20% higher ranking performance.

Reverse clicks scores zero on this subset by construction, because it can only recommend articles whose reversed pair appeared in training.

### Recommendation Overlap

Recommendations from the original and fine-tuned models were grouped according to which model identified them.

| Recommendation category | Observed click match rate |
|---|---:|
| Shared by both models | 35.3% |
| Fine-tuned model only | 14.5% |
| Original model only | 7.0% |

Recommendations unique to the fine-tuned model were approximately twice as likely to match observed reader clicks as those unique to the original model.

### Relevance and Novelty

![Relevance and novelty](results/figures/relevance_novelty_test.png)

The Balanced curiosity setting achieved the highest NDCG@10. Moving toward Unexpected increased recommendation novelty but reduced agreement with observed reader behavior.

### Training Loss

![Contrastive training loss](results/figures/train_loss.png)

Training loss decreased across 3,907 optimization steps.

## Reproducing the Experiments

To reproduce the data pipeline, training, and evaluation from scratch, first clone the repository and install the dependencies using the Quick Start instructions.

### 1. Download and prepare the dataset

```bash
uv run scripts/download_data.py
uv run scripts/build_dataset.py
uv run scripts/fetch_text.py --contact you@example.com
```

The raw clickstream download is approximately 441 MB compressed. Retrieving article introductions took approximately two hours using batched MediaWiki API requests.

### 2. Evaluate baseline models

```bash
uv run scripts/run_baselines.py
uv run scripts/run_baselines.py --split test
```

Pretrained article embeddings are cached and reused across evaluations. On CPU, computing them took about 14 minutes for MiniLM and 46 minutes for BGE-small.

### 3. Fine-tune BGE-small

```bash
uv run scripts/train.py
```

Training took approximately two hours on a Google Colab T4 GPU. CPU training time was not benchmarked. Training on Apple's MPS backend failed with PyTorch 2.15 on macOS 14.5, so a GPU runtime such as Colab is recommended.

### 4. Evaluate recommendation overlap

```bash
uv run scripts/disagreement.py
uv run scripts/disagreement.py --split test
```

### 5. Evaluate the curiosity slider

```bash
uv run scripts/slider_eval.py
uv run scripts/slider_eval.py --split test
```

Experimental results and figures are saved in `results/`.

## Repository Structure

```text
app/                Streamlit fallback interface
docs/               Design specification and application screenshots
examples/vault/     Sample Markdown notes
results/            Experimental results and figures
scripts/            Data preparation, training and evaluation
src/white_space/    Model, recommendation logic, evaluation and API
web/                D3.js frontend
CLAUDE.md           Working rules for the coding agent
```

Processed datasets, model weights, and embedding caches are excluded from Git and distributed through the [artifact release](https://github.com/elysia-suhandinata/white-space/releases/tag/data-v1).

## Technologies

- Python
- PyTorch
- Sentence Transformers
- FastAPI
- D3.js
- uv

## Limitations

Wikipedia browsing behavior is influenced by existing hyperlinks, article popularity, and current events. Novelty measures article rarity rather than perceived usefulness or surprise.

The experimental results demonstrate improved prediction of reader behavior, but a separate user study would be required to establish whether the recommendations improve knowledge discovery.

## Data Sources and References

- [Wikipedia Clickstream](https://dumps.wikimedia.org/other/clickstream/), November 2026 English release.
- [MediaWiki API](https://en.wikipedia.org/w/api.php), used to retrieve article introductions.
- [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2)

Wulczyn, E., & Taraborelli, D. (2015). *Wikipedia Clickstream*. Figshare. https://doi.org/10.6084/m9.figshare.1305770

Xiao, S., Liu, Z., Zhang, P., Muennighoff, N., Lian, D., & Nie, J.-Y. (2023). *C-Pack: Packed Resources for General Chinese Embeddings*. https://arxiv.org/abs/2309.07597

Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. https://arxiv.org/abs/1908.10084

## Development

Implementation was carried out with Claude Code under the working rules in `CLAUDE.md`. The project report discusses how the agent was used and where its output needed checking.

## License

The source code is licensed under the MIT License. Wikipedia-derived article text is used under CC BY-SA 4.0.

## Author

Elysia Suhandinata

Developed as an individual final project for the Deep Learning and AI course at Columbia University, Fall 2026.