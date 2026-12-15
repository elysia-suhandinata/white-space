"""Fetch the introduction of every article in the dataset from Wikipedia.

Run scripts/build_dataset.py first, then:
    uv run scripts/fetch_text.py --limit 200   # small test
    uv run scripts/fetch_text.py               # everything

Stop it at any time with Ctrl+C; running it again carries on where it left off.
"""

import argparse
import gzip
import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from build_dataset import PROCESSED_DIR, SEED

API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "clickstream-text-fetcher/1.0 (student research script{contact})"
BATCH_SIZE = 20  # The API returns at most 20 intros per request.
PAUSE_SECONDS = 1.0
MAX_ATTEMPTS = 6

PROGRESS_PATH = PROCESSED_DIR / "article_text_progress.jsonl"
OUTPUT_PATH = PROCESSED_DIR / "article_text.parquet"


def collect_titles() -> list[str]:
    """Return every title in the three splits, in a fixed random order."""
    columns = []
    for name in ("train", "validation", "test"):
        split = pd.read_parquet(
            PROCESSED_DIR / f"{name}.parquet", columns=["prev", "curr"]
        )
        columns += [split["prev"], split["curr"]]
    titles = np.sort(pd.concat(columns).unique().astype(object))
    # Shuffling means the first 200 titles are a fair sample of the whole set.
    np.random.default_rng(SEED).shuffle(titles)
    return titles.tolist()


def load_progress(path: Path) -> dict[str, str | None]:
    """Read saved results as {title: intro}, where None means no text was found."""
    done = {}
    if not path.exists():
        return done
    with open(path, "rb+") as file:
        good_end = 0
        for line in file:
            # If the script was killed mid-write, the last line is incomplete.
            if not line.endswith(b"\n"):
                break
            record = json.loads(line)
            done[record["title"]] = record["text"]
            good_end += len(line)
        # Cut off an incomplete last line so new results start on a fresh one.
        file.truncate(good_end)
    return done


def call_api(params: dict, user_agent: str) -> dict:
    """Make one API request, waiting longer after each temporary failure."""
    request = urllib.request.Request(
        f"{API_URL}?{urllib.parse.urlencode(params)}",
        headers={"User-Agent": user_agent, "Accept-Encoding": "gzip"},
    )
    for attempt in range(MAX_ATTEMPTS):
        wait = 5 * 2**attempt
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
            data = json.loads(body)
            if "error" not in data:
                return data
            if data["error"]["code"] not in ("maxlag", "ratelimited"):
                raise RuntimeError(f"Wikipedia API error: {data['error']}")
            problem = data["error"]["code"]
        except urllib.error.HTTPError as error:
            # 429 means "slow down" and 5xx means a server problem: retry those.
            if error.code != 429 and error.code < 500:
                raise
            retry_after = error.headers.get("Retry-After", "")
            if retry_after.isdigit():
                wait = max(wait, int(retry_after))
            problem = f"HTTP {error.code}"
        except (OSError, EOFError, http.client.HTTPException, ValueError) as error:
            problem = f"{type(error).__name__}: {error}"
        if attempt < MAX_ATTEMPTS - 1:
            print(f"  {problem}; retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Giving up after {MAX_ATTEMPTS} attempts: {problem}")


def fetch_batch(titles: list[str], user_agent: str) -> dict[str, str | None]:
    """Return {title: intro} for up to 20 titles."""
    params = {
        "action": "query",
        "prop": "extracts",
        "exintro": 1,
        "explaintext": 1,
        "exlimit": BATCH_SIZE,
        "redirects": 1,
        "titles": "|".join(titles),
        "format": "json",
        "formatversion": 2,
        "maxlag": 5,
    }
    renamed = {}
    intros = {}
    continuation = {}
    while True:
        data = call_api(params | continuation, user_agent)
        query = data.get("query", {})
        # The API answers under the final page name. Remember each renaming
        # ("A_b" -> "A b", or a redirect) to trace answers back to our titles.
        for change in query.get("normalized", []) + query.get("redirects", []):
            renamed[change["from"]] = change["to"]
        for page in query.get("pages", []):
            if page.get("extract"):
                intros[page["title"]] = page["extract"].strip()
        if "continue" not in data:
            break
        # The answer was cut short, so ask for the rest.
        continuation = data["continue"]
        time.sleep(PAUSE_SECONDS)

    results = {}
    for title in titles:
        name = title
        seen = set()
        while name in renamed and name not in seen:
            seen.add(name)
            name = renamed[name]
        results[title] = intros.get(name) or None
    return results


def fetch_all(titles: list[str], done: dict, user_agent: str) -> None:
    """Fetch the titles not in done, saving to the progress file after each batch."""
    todo = [title for title in titles if title not in done]
    print(f"Already fetched: {len(titles) - len(todo):,}. To fetch: {len(todo):,}")

    with open(PROGRESS_PATH, "a", encoding="utf-8") as file:
        for start in range(0, len(todo), BATCH_SIZE):
            if start > 0:
                time.sleep(PAUSE_SECONDS)
            results = fetch_batch(todo[start : start + BATCH_SIZE], user_agent)
            for title, text in results.items():
                record = {"title": title, "text": text}
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            done.update(results)

            fetched = start + len(results)
            if (start // BATCH_SIZE + 1) % 50 == 0 or fetched == len(todo):
                print(f"  {fetched:,} / {len(todo):,}", flush=True)


def print_summary(titles: list[str], done: dict) -> None:
    """Print counts, the median intro length and 3 examples."""
    table = pd.DataFrame({"title": titles, "text": [done[t] for t in titles]})
    with_text = table.dropna(subset="text")
    words = with_text["text"].str.split().str.len()

    print(f"\nTitles requested: {len(table):,}")
    print(f"Titles with text: {len(with_text):,}")
    print(f"Titles missing:   {len(table) - len(with_text):,}")
    print(f"Median intro length: {words.median():.0f} words")
    print("\n3 example intros (first 300 characters):")
    examples = with_text.sample(min(3, len(with_text)), random_state=SEED)
    for row in examples.itertuples():
        print(f"\n{row.title}\n  {row.text[:300]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="only fetch the first N titles")
    parser.add_argument(
        "--contact", help="email or web page Wikipedia can use to reach you"
    )
    args = parser.parse_args()
    contact = f"; contact: {args.contact}" if args.contact else ""
    user_agent = USER_AGENT.format(contact=contact)

    all_titles = collect_titles()
    titles = all_titles[: args.limit]
    print(f"Titles in dataset: {len(all_titles):,}. This run: {len(titles):,}")

    done = load_progress(PROGRESS_PATH)
    fetch_all(titles, done, user_agent)

    # Save everything fetched so far, so a small test run never shrinks the file.
    saved = [title for title in all_titles if title in done]
    table = pd.DataFrame({"title": saved, "text": [done[t] for t in saved]})
    table.to_parquet(OUTPUT_PATH, index=False)

    print_summary(titles, done)


if __name__ == "__main__":
    main()
