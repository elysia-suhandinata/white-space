# White Space

## Working rules

- **Claude writes the code**, except files the user declares as theirs.
- **User-owned files:** never edit them and never commit them. Read them
  when needed; review them only when asked, pointing out bugs and explaining
  them without rewriting the code or supplying a fix. Stage files by name
  (never `git add -A` or `git commit -a`) so they are never swept in.
  Declared so far: none.
- **One small step at a time.** Do only the task asked, then stop.
- **Explain simply**: say what the code does and why each decision was made.
- **Show changes before committing.** Commit only when asked.
- **Never push.**
- **Never invent results.** Report only numbers produced by running the code.

## Project

Individual final project for a deep learning course. Goal: learn which
Wikipedia articles people actually click to next, and test whether a model
trained on those clicks surfaces more interesting connections than plain
text similarity. End state: a FastAPI backend serving a vanilla-JS/D3 web
app at /, with three views — Explore (grow a map comparing the two models
from one topic), My notes (related topics a folder of markdown notes does
not mention) and Model Lab (experimental results).

- Data pipeline, run in order with `uv run scripts/<name>.py`:
  `download_data.py` → `build_dataset.py` → `fetch_text.py` →
  `run_baselines.py`.
- Library code lives in `src/white_space/` and is imported as `white_space`.
- `data/` is git-ignored and recreated by the scripts. `results/` is committed.

### Bar to beat

Best click-only baseline is weighted co-target. On the validation rows
where the reverse edge is **not** in train (`not_reverse_in_train`), it
scores Recall@10 0.123 and NDCG@10 0.184. New models have to clear this.
