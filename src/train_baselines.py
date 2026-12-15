"""Train MLP (with preprocessing ablation), BiLSTM, and BiLSTM + Additive Self-Attention."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader

from src.config import (
    CHECKPOINTS_DIR,
    MAX_SEQ_LEN,
    METRICS_DIR,
    SEED,
    SPLITS_DIR,
    ensure_dirs,
    get_device,
    set_seed,
)
from src.datasets import HeadlineSequenceDataset, Vocab, collate_sequence_batch
from src.models.bilstm import BiLSTMAttentionClassifier, BiLSTMClassifier
from src.models.mlp import predict_mlp, train_and_save_mlp


def _dir_size_mb(path: Path) -> float:
    return round(sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 * 1024), 3)


def _train_sequence_model(
    model_key: str,
    display_name: str,
    with_attention: bool,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    vocab: Vocab,
    save_dir: Path,
    batch_size: int = 128,
    max_epochs: int = 15,
    lr: float = 1e-3,
    patience: int = 3,
) -> dict[str, Any]:
    set_seed(SEED)
    device = get_device()

    train_ds = HeadlineSequenceDataset(
        train_df["headline_trad"].tolist(), train_df["label"].tolist(), vocab, max_len=MAX_SEQ_LEN
    )
    val_ds = HeadlineSequenceDataset(
        val_df["headline_trad"].tolist(), val_df["label"].tolist(), vocab, max_len=MAX_SEQ_LEN
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_sequence_batch)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_sequence_batch)

    cls = BiLSTMAttentionClassifier if with_attention else BiLSTMClassifier
    model = cls(vocab_size=len(vocab), embed_dim=128, hidden_dim=128, num_layers=2, dropout=0.3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    criterion = nn.BCEWithLogitsLoss()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: list[dict[str, float]] = []
    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        n_train = 0
        for input_ids, lengths, labels in train_loader:
            input_ids = input_ids.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            out = model(input_ids, lengths)
            logits = out[0] if with_attention else out
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(labels)
            n_train += len(labels)

        train_loss = train_loss_sum / n_train

        model.eval()
        val_loss_sum = 0.0
        n_val = 0
        val_probs_list = []
        val_labels_list = []
        with torch.no_grad():
            for input_ids, lengths, labels in val_loader:
                input_ids = input_ids.to(device)
                lengths = lengths.to(device)
                labels = labels.to(device)
                out = model(input_ids, lengths)
                logits = out[0] if with_attention else out
                loss = criterion(logits, labels)
                val_loss_sum += float(loss.item()) * len(labels)
                n_val += len(labels)
                val_probs_list.append(torch.sigmoid(logits).cpu().numpy())
                val_labels_list.append(labels.cpu().numpy())

        val_loss = val_loss_sum / n_val
        val_probs = np.concatenate(val_probs_list)
        val_true = np.concatenate(val_labels_list).astype(int)
        val_preds = (val_probs >= 0.5).astype(int)
        val_f1 = float(f1_score(val_true, val_preds, average="macro"))
        val_acc = float(accuracy_score(val_true, val_preds))

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_f1": round(val_f1, 5),
                "val_acc": round(val_acc, 5),
            }
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    train_time_sec = round(time.perf_counter() - t0, 2)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if device.type == "cuda"
        else 0.0
    )

    assert best_state is not None
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "config": model.config}, save_dir / "model.pt")
    vocab.save(save_dir / "vocab.json")
    disk_size_mb = _dir_size_mb(save_dir)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "model_key": model_key,
        "model_name": display_name,
        "vocab_size": len(vocab),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": 100.0,
        "best_val_f1": round(best_val_f1, 5),
        "train_time_sec": train_time_sec,
        "peak_vram_mb": peak_vram_mb,
        "disk_size_mb": disk_size_mb,
        "history": history,
    }


def run_baselines() -> dict[str, Any]:
    """Train preprocessing ablation + MLP + BiLSTM + BiLSTM+Attention."""
    ensure_dirs()
    train_df = pd.read_csv(SPLITS_DIR / "train.csv")
    val_df = pd.read_csv(SPLITS_DIR / "val.csv")
    test_df = pd.read_csv(SPLITS_DIR / "test.csv")

    print("[1/4] Running MLP preprocessing ablation (aggressive vs sarcasm-aware)...")
    aggr_res = train_and_save_mlp(
        train_df["headline_aggr"].fillna("").tolist(),
        train_df["label"].tolist(),
        val_df["headline_aggr"].fillna("").tolist(),
        val_df["label"].tolist(),
        save_dir=CHECKPOINTS_DIR / "mlp_aggr_tmp",
        seed=SEED,
        save_artifacts=False,
    )
    aggr_test_probs = predict_mlp(
        aggr_res["bundle"], test_df["headline_aggr"].fillna("").tolist(), already_preprocessed=True
    )
    aggr_test_preds = (aggr_test_probs >= 0.5).astype(int)

    print("[2/4] Training final MLP (TF-IDF, sarcasm-aware preprocessing)...")
    mlp_res = train_and_save_mlp(
        train_df["headline_trad"].fillna("").tolist(),
        train_df["label"].tolist(),
        val_df["headline_trad"].fillna("").tolist(),
        val_df["label"].tolist(),
        save_dir=CHECKPOINTS_DIR / "mlp",
        seed=SEED,
        save_artifacts=True,
    )
    trad_test_probs = predict_mlp(
        mlp_res["bundle"], test_df["headline_trad"].fillna("").tolist(), already_preprocessed=True
    )
    trad_test_preds = (trad_test_probs >= 0.5).astype(int)

    y_test = test_df["label"].to_numpy()
    ablation = {
        "aggressive_cleaning": {
            "description": "Stopword + noktalama + rakam silindi",
            "val_macro_f1": aggr_res["best_val_f1"],
            "test_accuracy": round(float(accuracy_score(y_test, aggr_test_preds)), 5),
            "test_macro_f1": round(float(f1_score(y_test, aggr_test_preds, average="macro")), 5),
        },
        "sarcasm_aware_cleaning": {
            "description": "Stopword korundu, <num> + ayrik noktalama",
            "val_macro_f1": mlp_res["best_val_f1"],
            "test_accuracy": round(float(accuracy_score(y_test, trad_test_preds)), 5),
            "test_macro_f1": round(float(f1_score(y_test, trad_test_preds, average="macro")), 5),
        },
    }
    ablation["f1_gain_sarcasm_aware"] = round(
        ablation["sarcasm_aware_cleaning"]["test_macro_f1"]
        - ablation["aggressive_cleaning"]["test_macro_f1"],
        5,
    )
    (METRICS_DIR / "preprocessing_ablation.json").write_text(
        json.dumps(ablation, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Preprocessing ablation:", json.dumps(ablation, indent=2))

    # Build train-only vocabulary for BiLSTM & BiLSTM+Attention
    vocab = Vocab(min_freq=2).fit(train_df["headline_trad"].fillna("").tolist())
    print(f"Train-only vocabulary size (min_freq=2): {len(vocab)}")

    print("[3/4] Training from-scratch BiLSTM...")
    bilstm_res = _train_sequence_model(
        model_key="bilstm",
        display_name="BiLSTM",
        with_attention=False,
        train_df=train_df,
        val_df=val_df,
        vocab=vocab,
        save_dir=CHECKPOINTS_DIR / "bilstm",
    )

    print("[4/4] Training custom BiLSTM + Additive Self-Attention...")
    attn_res = _train_sequence_model(
        model_key="bilstm_attention",
        display_name="BiLSTM + Attention",
        with_attention=True,
        train_df=train_df,
        val_df=val_df,
        vocab=vocab,
        save_dir=CHECKPOINTS_DIR / "bilstm_attention",
    )

    mlp_summary = {k: v for k, v in mlp_res.items() if k != "bundle"}
    mlp_summary["model_key"] = "mlp"

    all_results = {
        "mlp": mlp_summary,
        "bilstm": bilstm_res,
        "bilstm_attention": attn_res,
    }
    (METRICS_DIR / "baselines_results.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for k, res in all_results.items():
        print(
            f"  -> {res['model_name']}: val_F1={res['best_val_f1']:.4f}, "
            f"params={res['trainable_params']:,}, time={res['train_time_sec']}s, "
            f"peak_vram={res['peak_vram_mb']}MB, disk={res['disk_size_mb']}MB"
        )
    return all_results


if __name__ == "__main__":
    run_baselines()
