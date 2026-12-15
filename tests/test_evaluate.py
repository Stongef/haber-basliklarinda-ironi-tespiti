import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.datasets import Vocab
from src.evaluate import (
    _eval_sequence_probs,
    build_error_analysis,
    compute_classification_metrics,
)
from src.models.bilstm import BiLSTMAttentionClassifier


def test_sequence_eval_latency_includes_tokenization(tmp_path: Path, monkeypatch):
    vocab = Vocab(min_freq=1).fit(["hello world", "great news"])
    model = BiLSTMAttentionClassifier(vocab_size=len(vocab), embed_dim=8, hidden_dim=8)
    torch.save({"state_dict": model.state_dict(), "config": model.config}, tmp_path / "model.pt")
    vocab.save(tmp_path / "vocab.json")

    orig_encode = Vocab.encode

    def slow_encode(self, text, max_len=64):
        time.sleep(0.005)
        return orig_encode(self, text, max_len=max_len)

    monkeypatch.setattr(Vocab, "encode", slow_encode)
    probs, latency_ms = _eval_sequence_probs(
        tmp_path,
        with_attention=True,
        texts=["hello world"] * 6,
        labels=[1] * 6,
        device=torch.device("cpu"),
    )
    assert len(probs) == 6
    assert latency_ms >= 4.0, f"Expected tokenization time included in latency, got {latency_ms}ms"


def test_compute_classification_metrics_keys_and_values():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    m = compute_classification_metrics(y_true, y_prob)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["confusion_matrix"] == [[2, 0], [0, 2]]


def test_build_error_analysis_extracts_fp_fn_and_disagreements():
    df = pd.DataFrame(
        {
            "headline": [
                "real absurd news",
                "subtle satire",
                "clear satire",
                "clear real",
            ],
            "label": [0, 1, 1, 0],
        }
    )
    probs = {
        "MLP (TF-IDF)": np.array([0.85, 0.20, 0.40, 0.10]),
        "BiLSTM + Attention": np.array([0.80, 0.30, 0.85, 0.15]),
        "RoBERTa Full FT": np.array([0.90, 0.15, 0.95, 0.05]),
        "RoBERTa + LoRA": np.array([0.35, 0.18, 0.92, 0.08]),
    }
    ea = build_error_analysis(df, probs)
    assert len(ea["top_false_positives"]) >= 1
    assert len(ea["top_false_negatives"]) >= 1
    assert len(ea["mlp_wrong_deep_right"]) >= 1
    assert len(ea["full_ft_vs_lora_disagreements"]) >= 1
