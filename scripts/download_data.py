"""Download the November 2026 English Wikipedia clickstream and summarise its links.

Run from anywhere inside the project with:
    uv run scripts/download_data.py
"""

import csv
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

MONTH = "2026-11"
FILENAME = f"clickstream-enwiki-{MONTH}.tsv.gz"
URL = f"https://dumps.wikimedia.org/other/clickstream/{MONTH}/{FILENAME}"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / FILENAME

# The file has no header row, so we name the columns ourselves.
COLUMNS = ["prev", "curr", "type", "n"]


def download(url: str, destination: Path) -> None:
    """Save url to destination, unless it has already been downloaded."""
    if destination.exists():
        print(f"Already downloaded: {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    # Download under a temporary name and rename at the end, so an interrupted
    # download is never mistaken for a complete file.
    partial = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(
        url, headers={"User-Agent": "clickstream-download-script/1.0"}
    )

    print(f"Downloading {url}")
    with urllib.request.urlopen(request, timeout=60) as response:
        expected_size = int(response.headers["Content-Length"])
        with open(partial, "wb") as file:
            shutil.copyfileobj(response, file)

    actual_size = partial.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            f"Incomplete download: got {actual_size:,} of {expected_size:,} bytes"
        )
    partial.rename(destination)
    print(f"Saved to {destination}")


def load_links(path: Path) -> pd.DataFrame:
    """Return only the rows where a reader clicked a link between two articles."""
    chunks = pd.read_csv(
        path,
        sep="\t",
        names=COLUMNS,
        # Titles can contain quote marks; treat them as ordinary characters.
        quoting=csv.QUOTE_NONE,
        # Keep titles such as "NaN" or "null" as text, not missing values.
        keep_default_na=False,
        # Read a million rows at a time to limit memory use.
        chunksize=1_000_000,
    )
    links = [chunk[chunk["type"] == "link"] for chunk in chunks]
    return pd.concat(links, ignore_index=True)


def main() -> None:
    download(URL, RAW_PATH)

    print("Reading the file and keeping only 'link' rows...")
    links = load_links(RAW_PATH)

    print(f"\nLink rows: {len(links):,}")
    print("\n20 most-clicked pairs:")
    print(links.nlargest(20, "n")[["prev", "curr", "n"]].to_string(index=False))


if __name__ == "__main__":
    main()
