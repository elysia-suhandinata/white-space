"""Download the prebuilt artifacts bundle from a GitHub Release and
unpack it into place.

The archive contains the files a fresh checkout cannot regenerate
quickly:

    models/bge-small-clicks/                    the fine-tuned encoder
    data/processed/embeddings/
        BAAI__bge-small-en-v1.5.npz             semantic baseline cache
        bge_small_finetuned.npz                 click-trained cache
    data/processed/
        article_text.parquet                    intros scraped from
                                                Wikipedia
        train.parquet
        validation.parquet
        test.parquet

Usage:
    uv run scripts/fetch_artifacts.py                 # default release
    uv run scripts/fetch_artifacts.py --url URL       # override the
                                                      # archive URL
    uv run scripts/fetch_artifacts.py --force         # re-download even
                                                      # if files exist

Nothing is written outside the project root. The archive is unzipped
relative to the project root; extra entries would land in-place.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_NAME = "white-space-data.zip"

# The release URL for the published bundle. When the user cuts a new
# data release, they update this (or pass --url). The tag convention is
# data-vN so the code release and the data release can bump
# independently.
DEFAULT_URL = (
    "https://github.com/elysia-suhandinata/white-space/releases/download/"
    "data-v1/white-space-data.zip"
)

EXPECTED_FILES: list[Path] = [
    Path("models/bge-small-clicks/model.safetensors"),
    Path("models/bge-small-clicks/config.json"),
    Path("data/processed/embeddings/BAAI__bge-small-en-v1.5.npz"),
    Path("data/processed/embeddings/bge_small_finetuned.npz"),
    Path("data/processed/article_text.parquet"),
    Path("data/processed/train.parquet"),
    Path("data/processed/validation.parquet"),
    Path("data/processed/test.parquet"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--url", default=DEFAULT_URL,
        help=f"Archive URL to download. Default: {DEFAULT_URL}",
    )
    p.add_argument(
        "--force", action="store_true",
        help="Re-download even if the expected files already exist.",
    )
    p.add_argument(
        "--keep-archive", action="store_true",
        help="Keep the downloaded .zip after unpacking (default: delete).",
    )
    return p.parse_args()


def already_have(files: list[Path]) -> bool:
    return all((PROJECT_ROOT / f).exists() for f in files)


def download_to(url: str, dest: Path, chunk: int = 1 << 20) -> None:
    """Stream the archive to `dest` with a progress line. Raises
    SystemExit with a user-facing explanation on any failure."""
    print(f"Downloading\n  {url}\ninto\n  {dest}")
    try:
        with urllib.request.urlopen(url) as resp, open(dest, "wb") as out:
            size = int(resp.headers.get("Content-Length", "0"))
            read = 0
            last = time.perf_counter()
            while True:
                buf = resp.read(chunk)
                if not buf:
                    break
                out.write(buf)
                read += len(buf)
                now = time.perf_counter()
                if now - last > 0.5:
                    if size:
                        pct = read / size * 100
                        print(
                            f"  {read / 1e6:,.1f} / {size / 1e6:,.1f} MB "
                            f"({pct:.1f}%)",
                            end="\r",
                        )
                    else:
                        print(f"  {read / 1e6:,.1f} MB", end="\r")
                    last = now
            print()
    except urllib.error.HTTPError as e:
        raise SystemExit(
            f"\nFailed to download {url}\n"
            f"  HTTP {e.code} {e.reason}\n\n"
            "If the GitHub Release or asset does not exist yet, cut the "
            "release and upload the archive, then rerun this script. "
            "If the URL changed, pass --url <new-url>."
        )
    except urllib.error.URLError as e:
        raise SystemExit(
            f"\nFailed to download {url}\n"
            f"  {e.reason}\n\n"
            "Check your network connection. If you are offline, build "
            "the archive locally following README.md and skip this "
            "script."
        )
    except Exception as e:
        raise SystemExit(f"\nFailed to download {url}\n  {e}")


def unpack(archive: Path) -> None:
    print(f"Unpacking into {PROJECT_ROOT} ...")
    with zipfile.ZipFile(archive, "r") as z:
        for info in z.infolist():
            # Refuse absolute paths or ".." so a malformed archive
            # cannot overwrite files outside the project.
            name = info.filename
            if name.startswith("/") or ".." in Path(name).parts:
                raise SystemExit(f"Refusing to extract unsafe path: {name}")
        z.extractall(PROJECT_ROOT)


def main() -> None:
    args = parse_args()
    if already_have(EXPECTED_FILES) and not args.force:
        print(
            "All expected files are already in place. Nothing to do.\n"
            "Pass --force to re-download anyway."
        )
        return

    dest = PROJECT_ROOT / f".{ARCHIVE_NAME}.part"
    download_to(args.url, dest)
    try:
        unpack(dest)
    finally:
        if dest.exists() and not args.keep_archive:
            dest.unlink()

    missing = [str(f) for f in EXPECTED_FILES if not (PROJECT_ROOT / f).exists()]
    if missing:
        print("\nWarning: the archive did not contain every expected file:")
        for m in missing:
            print(f"  - {m}")
        sys.exit(1)
    print("All expected files present. Ready to run the app.")


if __name__ == "__main__":
    main()
