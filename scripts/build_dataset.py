"""Turn the raw clickstream into train, validation and test sets.

Run scripts/download_data.py first, then:
    uv run scripts/build_dataset.py
"""

import numpy as np
import pandas as pd

from download_data import PROJECT_ROOT, RAW_PATH, load_links

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
N_ARTICLES = 100_000
SEED = 42

NAVIGATION_PREFIXES = ("List_of", "Lists_of", "Deaths_in", "Outline_of", "Index_of")


def is_navigation(titles: pd.Series) -> pd.Series:
    """Mark pages that exist to route readers elsewhere, not to cover a topic."""
    return (
        (titles == "Main_Page")
        | titles.str.startswith(NAVIGATION_PREFIXES)
        | titles.str.contains("(disambiguation)", regex=False)
    )


def remove_navigation(links: pd.DataFrame) -> pd.DataFrame:
    """Drop pairs where either the source or the target is a navigation page."""
    return links[~(is_navigation(links["prev"]) | is_navigation(links["curr"]))]


def keep_top_articles(links: pd.DataFrame, n_articles: int) -> pd.DataFrame:
    """Keep pairs whose source and target are both among the most-clicked articles."""
    clicks_out = links.groupby("prev")["n"].sum()
    clicks_in = links.groupby("curr")["n"].sum()
    # fill_value=0 handles articles that only ever appear on one side.
    total = clicks_out.add(clicks_in, fill_value=0)
    # Sort by title first so that ties in clicks are always broken the same way.
    total = total.sort_index().sort_values(ascending=False, kind="stable")
    top = total.index[:n_articles]
    return links[links["prev"].isin(top) & links["curr"].isin(top)]


def split_sources(pairs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Give 80/10/10% of source articles to train/validation/test."""
    # Sort before shuffling so the seed always gives the same split.
    sources = np.sort(pairs["prev"].unique().astype(object))
    np.random.default_rng(SEED).shuffle(sources)

    train_end = int(0.8 * len(sources))
    validation_end = int(0.9 * len(sources))
    groups = {
        "train": sources[:train_end],
        "validation": sources[train_end:validation_end],
        "test": sources[validation_end:],
    }
    return {
        name: pairs[pairs["prev"].isin(group)].reset_index(drop=True)
        for name, group in groups.items()
    }


def check_splits(splits: dict[str, pd.DataFrame], n_pairs: int) -> None:
    """Stop if a source is in two splits, or if any pair was lost or repeated."""
    train, validation, test = (set(split["prev"]) for split in splits.values())
    assert train.isdisjoint(validation), "Source article in train and validation"
    assert train.isdisjoint(test), "Source article in train and test"
    assert validation.isdisjoint(test), "Source article in validation and test"
    assert sum(len(split) for split in splits.values()) == n_pairs, "Pairs lost"


def add_reverse_in_train(split: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Mark pairs A -> B where train contains the opposite direction, B -> A."""
    train_pairs = pd.MultiIndex.from_frame(train[["prev", "curr"]])
    reversed_pairs = pd.MultiIndex.from_frame(split[["curr", "prev"]])
    return split.assign(reverse_in_train=reversed_pairs.isin(train_pairs))


def print_examples(test: pd.DataFrame) -> None:
    """Show the top 5 targets for 5 random test articles."""
    sources = test["prev"].drop_duplicates().sample(5, random_state=SEED)
    for source in sources:
        top = test[test["prev"] == source].nlargest(5, "n")
        print(f"\n{source}")
        for row in top.itertuples():
            print(f"  {row.share:6.1%}  {row.curr}  ({row.n:,} clicks)")


def main() -> None:
    print("Loading link rows...")
    links = load_links(RAW_PATH)
    print(f"Link rows: {len(links):,}")

    links = remove_navigation(links)
    print(f"After removing navigation pages: {len(links):,}")

    # Count each source's outgoing clicks before cutting to the top articles,
    # so share means "of all link clicks leaving this article".
    outgoing = links.groupby("prev")["n"].sum()

    pairs = keep_top_articles(links, N_ARTICLES)
    pairs = pairs[["prev", "curr", "n"]].copy()
    pairs["share"] = pairs["n"] / pairs["prev"].map(outgoing)

    splits = split_sources(pairs)
    check_splits(splits, len(pairs))
    for name in ("validation", "test"):
        splits[name] = add_reverse_in_train(splits[name], splits["train"])

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        split.to_parquet(PROCESSED_DIR / f"{name}.parquet", index=False)

    articles = pd.concat([pairs["prev"], pairs["curr"]]).nunique()
    print(f"\nArticles kept: {articles:,} (of the top {N_ARTICLES:,})")
    print(f"Pairs kept: {len(pairs):,}")
    for name, split in splits.items():
        print(f"  {name}: {len(split):,} pairs, {split['prev'].nunique():,} sources")

    reverse_fraction = splits["test"]["reverse_in_train"].mean()
    print(f"Test pairs whose reverse is in train: {reverse_fraction:.1%}")

    print("\nTop targets for 5 random test articles:")
    print_examples(splits["test"])


if __name__ == "__main__":
    main()
