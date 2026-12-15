import pandas as pd

from src.data_prep import (
    clean_and_deduplicate,
    create_stratified_splits,
    preprocess_aggressive,
    preprocess_traditional,
    preprocess_transformer,
)


def test_clean_drops_article_link_and_resolves_duplicates():
    df = pd.DataFrame(
        [
            {
                "article_link": "https://theonion.com/1",
                "headline": "Not a 'great' day, 2025!",
                "is_sarcastic": 1,
            },
            {
                "article_link": "https://theonion.com/2",
                "headline": "  not a 'great' day, 2025! ",
                "is_sarcastic": 1,
            },
            {
                "article_link": "https://huffpost.com/3",
                "headline": "Conflicting Headline",
                "is_sarcastic": 0,
            },
            {
                "article_link": "https://theonion.com/4",
                "headline": "conflicting headline",
                "is_sarcastic": 1,
            },
            {
                "article_link": "https://huffpost.com/5",
                "headline": "Normal news story",
                "is_sarcastic": 0,
            },
        ]
    )
    cleaned, stats = clean_and_deduplicate(df)
    assert "article_link" not in cleaned.columns
    assert list(cleaned.columns) == ["headline", "headline_trad", "headline_aggr", "label"]
    assert len(cleaned) == 2
    assert stats["conflicting_removed"] == 2
    assert stats["exact_duplicates_removed"] == 1


def test_two_tier_preprocessing_preserves_sarcasm_cues():
    text = "Not 'literally' the 2025 plan!"
    trad = preprocess_traditional(text)
    aggr = preprocess_aggressive(text)
    trf = preprocess_transformer("  Not  'literally' the 2025 plan!\t")
    assert "not" in trad.split()
    assert "<num>" in trad.split()
    assert "!" in trad.split()
    assert "'" in trad.split()
    assert "not" not in aggr.split()
    assert "!" not in aggr
    assert trf == "Not 'literally' the 2025 plan!"


def test_stratified_splits_have_zero_overlap_and_exact_ratios():
    rows = [
        {
            "headline": f"Headline {i}",
            "headline_trad": "headline <num>",
            "headline_aggr": "headline",
            "label": i % 2,
        }
        for i in range(200)
    ]
    df = pd.DataFrame(rows)
    train_df, val_df, test_df = create_stratified_splits(df, seed=42)
    assert len(train_df) == 140 and len(val_df) == 30 and len(test_df) == 30
    assert set(train_df["headline"]).isdisjoint(set(val_df["headline"]))
    assert set(train_df["headline"]).isdisjoint(set(test_df["headline"]))
    assert set(val_df["headline"]).isdisjoint(set(test_df["headline"]))
