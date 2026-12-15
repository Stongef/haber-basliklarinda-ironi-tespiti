"""TF-IDF + PyTorch MLP baseline classifier."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import SEED, get_device, set_seed
from src.data_prep import preprocess_traditional


class TfidfMLP(nn.Module):
    """Two-hidden-layer MLP operating on TF-IDF features."""

    def __init__(
        self,
        input_dim: int,
        hidden1: int = 256,
        hidden2: int = 64,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _dir_size_mb(path: Path) -> float:
    total_bytes = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total_bytes / (1024 * 1024), 3)


def train_and_save_mlp(
    train_texts: list[str],
    train_labels: list[int],
    val_texts: list[str],
    val_labels: list[int],
    save_dir: Path,
    seed: int = SEED,
    max_features: int = 15000,
    batch_size: int = 128,
    max_epochs: int = 15,
    lr: float = 1e-3,
    patience: int = 3,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Fit TF-IDF strictly on train split, train PyTorch MLP with early stopping on val Macro-F1."""
    set_seed(seed)
    device = get_device()

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        token_pattern=r"(?u)\S+",
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)

    input_dim = X_train.shape[1]
    model = TfidfMLP(input_dim=input_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    criterion = nn.BCEWithLogitsLoss()

    y_train_np = np.asarray(train_labels, dtype=np.float32)
    y_val_np = np.asarray(val_labels, dtype=np.float32)

    num_train = X_train.shape[0]
    num_val = X_val.shape[0]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: list[dict[str, float]] = []
    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(num_train)
        train_loss_sum = 0.0
        for start in range(0, num_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = torch.from_numpy(X_train[idx].toarray().astype(np.float32)).to(device)
            yb = torch.from_numpy(y_train_np[idx]).to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(idx)

        train_loss = train_loss_sum / num_train

        model.eval()
        val_loss_sum = 0.0
        val_probs_list = []
        with torch.no_grad():
            for start in range(0, num_val, batch_size):
                xb = torch.from_numpy(X_val[start : start + batch_size].toarray().astype(np.float32)).to(device)
                yb = torch.from_numpy(y_val_np[start : start + batch_size]).to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss_sum += float(loss.item()) * len(yb)
                val_probs_list.append(torch.sigmoid(logits).cpu().numpy())

        val_loss = val_loss_sum / num_val
        val_probs = np.concatenate(val_probs_list)
        val_preds = (val_probs >= 0.5).astype(int)
        val_f1 = float(f1_score(y_val_np.astype(int), val_preds, average="macro"))
        val_acc = float(accuracy_score(y_val_np.astype(int), val_preds))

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
    model.load_state_dict(best_state)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    disk_size_mb = 0.0
    if save_artifacts:
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "input_dim": input_dim}, save_dir / "model.pt")
        joblib.dump(vectorizer, save_dir / "tfidf.joblib")
        disk_size_mb = _dir_size_mb(save_dir)

    return {
        "model_name": "MLP (TF-IDF)",
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": 100.0,
        "best_val_f1": round(best_val_f1, 5),
        "train_time_sec": train_time_sec,
        "peak_vram_mb": peak_vram_mb,
        "disk_size_mb": disk_size_mb,
        "history": history,
        "bundle": {"model": model.to("cpu").eval(), "vectorizer": vectorizer},
    }


def load_mlp_bundle(save_dir: Path, device: torch.device | None = None) -> dict[str, Any]:
    """Load saved TF-IDF vectorizer and PyTorch MLP weights offline."""
    dev = device or torch.device("cpu")
    ckpt = torch.load(save_dir / "model.pt", map_location=dev, weights_only=True)
    model = TfidfMLP(input_dim=int(ckpt["input_dim"])).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    vectorizer = joblib.load(save_dir / "tfidf.joblib")
    return {"model": model, "vectorizer": vectorizer, "device": dev}


def predict_mlp(
    bundle: dict[str, Any],
    texts: list[str],
    already_preprocessed: bool = False,
    batch_size: int = 256,
) -> np.ndarray:
    """Predict sarcasm probabilities for a list of headlines."""
    proc_texts = texts if already_preprocessed else [preprocess_traditional(t) for t in texts]
    X = bundle["vectorizer"].transform(proc_texts)
    model: TfidfMLP = bundle["model"]
    device = bundle.get("device", next(model.parameters()).device)
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, X.shape[0], batch_size):
            xb = torch.from_numpy(X[start : start + batch_size].toarray().astype(np.float32)).to(device)
            probs.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(probs) if probs else np.array([], dtype=np.float32)
