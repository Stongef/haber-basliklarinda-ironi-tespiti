"""Dataset download, leak-free cleaning, two-tier preprocessing, EDA, and stratified splitting."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from sklearn.model_selection import train_test_split

from src.config import (
    DATASET_MIRRORS,
    METRICS_DIR,
    RAW_DATA_PATH,
    SEED,
    SPLITS_DIR,
    ensure_dirs,
)

_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_WHITESPACE_RE = re.compile(r"\s+")
_NUM_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
_PUNCT_SEP_RE = re.compile(r"([.,!?;:'\"()\[\]\-–—])")
_AGGR_STRIP_RE = re.compile(r"[^a-z\s]")


def preprocess_transformer(text: str) -> str:
    """Minimal cleanup for pretrained RoBERTa (preserves casing, digits, punctuation, stopwords)."""
    if not isinstance(text, str):
        return ""
    cleaned = _CONTROL_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def preprocess_traditional(text: str) -> str:
    """Sarcasm-aware tokenization for MLP/BiLSTM: lowercase, <num>, separate punctuation, keep stopwords."""
    cleaned = preprocess_transformer(text).lower()
    cleaned = _NUM_RE.sub(" <num> ", cleaned)
    cleaned = _PUNCT_SEP_RE.sub(r" \1 ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def preprocess_aggressive(text: str) -> str:
    """Aggressive classical cleaning (used ONLY for the MLP ablation study): strips punctuation, digits, stopwords."""
    cleaned = preprocess_transformer(text).lower()
    cleaned = _AGGR_STRIP_RE.sub(" ", cleaned)
    tokens = [tok for tok in cleaned.split() if tok not in ENGLISH_STOP_WORDS and len(tok) > 1]
    return " ".join(tokens)


def load_raw_json_lines(raw_path: Path) -> pd.DataFrame:
    """Load JSON-lines dataset into a DataFrame."""
    records = []
    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return pd.DataFrame(records)


def download_dataset_if_needed(raw_path: Path = RAW_DATA_PATH, mirrors: list[str] | None = None) -> Path:
    """Download Sarcasm_Headlines_Dataset_v2.json if missing locally."""
    if raw_path.exists() and raw_path.stat().st_size > 100_000:
        return raw_path

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_urls = mirrors or DATASET_MIRRORS
    errors: list[str] = []
    for url in candidate_urls:
        try:
            resp = requests.get(url, timeout=60)
            if resp.status_code == 200 and len(resp.content) > 100_000:
                raw_path.write_bytes(resp.content)
                df_check = load_raw_json_lines(raw_path)
                if {"headline", "is_sarcastic"}.issubset(df_check.columns) and len(df_check) >= 25_000:
                    return raw_path
                errors.append(f"{url}: schema/row check failed ({len(df_check)} rows)")
            else:
                errors.append(f"{url}: HTTP {resp.status_code}")
        except Exception as exc:  # pragma: no cover - network dependent
            errors.append(f"{url}: {exc}")

    raise RuntimeError(
        "Failed to download Sarcasm_Headlines_Dataset_v2.json from all mirrors:\n" + "\n".join(errors)
    )


def clean_and_deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop article_link, remove empty/conflicting/duplicate headlines, and build two-tier text columns."""
    raw_rows = int(len(df))
    raw_class_counts = {int(k): int(v) for k, v in df["is_sarcastic"].value_counts().to_dict().items()}

    work = df[["headline", "is_sarcastic"]].copy()
    work["headline"] = work["headline"].map(preprocess_transformer)
    work["label"] = work["is_sarcastic"].astype(int)

    empty_mask = work["headline"].str.len() == 0
    empty_removed = int(empty_mask.sum())
    work = work.loc[~empty_mask].copy()

    work["_norm_key"] = work["headline"].str.lower()

    label_nunique = work.groupby("_norm_key")["label"].nunique()
    conflicting_keys = set(label_nunique[label_nunique > 1].index)
    conflict_mask = work["_norm_key"].isin(conflicting_keys)
    conflicting_removed = int(conflict_mask.sum())
    work = work.loc[~conflict_mask].copy()

    before_dedup = len(work)
    work = work.drop_duplicates(subset=["_norm_key"], keep="first").reset_index(drop=True)
    exact_duplicates_removed = int(before_dedup - len(work))

    work["headline_trad"] = work["headline"].map(preprocess_traditional)
    work["headline_aggr"] = work["headline"].map(preprocess_aggressive)

    cleaned = work[["headline", "headline_trad", "headline_aggr", "label"]].copy()
    stats = {
        "raw_rows": raw_rows,
        "raw_class_counts": raw_class_counts,
        "empty_removed": empty_removed,
        "conflicting_removed": conflicting_removed,
        "exact_duplicates_removed": exact_duplicates_removed,
        "clean_rows": int(len(cleaned)),
        "clean_class_counts": {int(k): int(v) for k, v in cleaned["label"].value_counts().to_dict().items()},
    }
    return cleaned, stats


def create_stratified_splits(
    df: pd.DataFrame,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create deterministic stratified 70% train / 15% val / 15% test splits."""
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=seed,
        stratify=df["label"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_df["label"],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def compute_eda_summary(
    cleaned: pd.DataFrame,
    clean_stats: dict[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute EDA statistics and distinctive n-grams for reporting and plotting."""
    word_lens = cleaned["headline"].str.split().str.len()
    char_lens = cleaned["headline"].str.len()

    def _length_stats(series: pd.Series) -> dict[str, float]:
        return {
            "mean": round(float(series.mean()), 2),
            "median": round(float(series.median()), 2),
            "std": round(float(series.std()), 2),
            "min": int(series.min()),
            "p95": round(float(np.percentile(series, 95)), 2),
            "p99": round(float(np.percentile(series, 99)), 2),
            "max": int(series.max()),
        }

    # Distinctive unigrams/bigrams on training set only (no test leakage)
    vec = CountVectorizer(ngram_range=(1, 2), min_df=10, max_features=5000)
    X_train = vec.fit_transform(train_df["headline_trad"])
    vocab = np.array(vec.get_feature_names_out())
    y_train = train_df["label"].to_numpy()
    pos_counts = np.asarray(X_train[y_train == 1].sum(axis=0)).ravel() + 1.0
    neg_counts = np.asarray(X_train[y_train == 0].sum(axis=0)).ravel() + 1.0
    pos_freq = pos_counts / pos_counts.sum()
    neg_freq = neg_counts / neg_counts.sum()
    log_odds = np.log(pos_freq / neg_freq)

    top_sarcastic_idx = np.argsort(log_odds)[-15:][::-1]
    top_non_sarcastic_idx = np.argsort(log_odds)[:15]

    return {
        "cleaning": clean_stats,
        "splits": {
            "train": {"rows": int(len(train_df)), "sarcastic": int(train_df["label"].sum()), "non_sarcastic": int((train_df["label"] == 0).sum())},
            "val": {"rows": int(len(val_df)), "sarcastic": int(val_df["label"].sum()), "non_sarcastic": int((val_df["label"] == 0).sum())},
            "test": {"rows": int(len(test_df)), "sarcastic": int(test_df["label"].sum()), "non_sarcastic": int((test_df["label"] == 0).sum())},
        },
        "word_length_overall": _length_stats(word_lens),
        "char_length_overall": _length_stats(char_lens),
        "word_length_by_class": {
            "non_sarcastic": _length_stats(word_lens[cleaned["label"] == 0]),
            "sarcastic": _length_stats(word_lens[cleaned["label"] == 1]),
        },
        "top_sarcastic_ngrams": [
            {"ngram": str(vocab[i]), "log_odds": round(float(log_odds[i]), 3)} for i in top_sarcastic_idx
        ],
        "top_non_sarcastic_ngrams": [
            {"ngram": str(vocab[i]), "log_odds": round(float(log_odds[i]), 3)} for i in top_non_sarcastic_idx
        ],
    }


def run_data_prep(
    raw_path: Path = RAW_DATA_PATH,
    splits_dir: Path = SPLITS_DIR,
    metrics_dir: Path = METRICS_DIR,
) -> dict[str, Any]:
    """End-to-end data preparation entrypoint."""
    ensure_dirs()
    download_dataset_if_needed(raw_path)
    raw_df = load_raw_json_lines(raw_path)
    cleaned, clean_stats = clean_and_deduplicate(raw_df)
    train_df, val_df, test_df = create_stratified_splits(cleaned, seed=SEED)

    # Assert strict zero overlap across splits
    train_keys = set(train_df["headline"].str.lower())
    val_keys = set(val_df["headline"].str.lower())
    test_keys = set(test_df["headline"].str.lower())
    assert train_keys.isdisjoint(val_keys), "Leakage detected between train and val!"
    assert train_keys.isdisjoint(test_keys), "Leakage detected between train and test!"
    assert val_keys.isdisjoint(test_keys), "Leakage detected between val and test!"

    splits_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)

    eda = compute_eda_summary(cleaned, clean_stats, train_df, val_df, test_df)
    (metrics_dir / "eda_summary.json").write_text(json.dumps(eda, indent=2, ensure_ascii=False), encoding="utf-8")
    return eda


if __name__ == "__main__":
    summary = run_data_prep()
    print(json.dumps(summary["cleaning"], indent=2))
    print(json.dumps(summary["splits"], indent=2))
