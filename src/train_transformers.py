"""Train RoBERTa-base (Full Fine-Tuning) and RoBERTa-base + LoRA (PEFT) on RTX 3060."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.config import (
    CHECKPOINTS_DIR,
    MAX_SEQ_LEN,
    METRICS_DIR,
    ROBERTA_BASE_CACHE_DIR,
    SEED,
    SPLITS_DIR,
    ensure_dirs,
    get_device,
    set_seed,
)
from src.models.transformer_utils import (
    build_roberta_full_ft,
    build_roberta_lora,
    count_parameters,
    download_roberta_base_cache,
)


class EncodedHeadlineDataset(Dataset):
    """Pre-tokenized RoBERTa dataset for fast GPU training."""

    def __init__(self, encodings: dict[str, torch.Tensor], labels: list[int]) -> None:
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def _dir_size_mb(path: Path) -> float:
    return round(sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 * 1024), 3)


def _train_single_transformer(
    model_key: str,
    display_name: str,
    model: nn.Module,
    tokenizer: Any,
    train_loader: DataLoader,
    val_loader: DataLoader,
    save_dir: Path,
    lr: float,
    max_epochs: int,
    patience: int = 2,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
) -> dict[str, Any]:
    set_seed(SEED)
    device = get_device()
    use_amp = device.type == "cuda"

    model = model.to(device)
    param_stats = count_parameters(model)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    total_steps = len(train_loader) * max_epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if use_amp:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    history: list[dict[str, float]] = []
    best_val_f1 = -1.0
    epochs_no_improve = 0
    save_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        n_train = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            bs = len(labels)
            train_loss_sum += float(loss.item()) * bs
            n_train += bs

        train_loss = train_loss_sum / n_train

        model.eval()
        val_loss_sum = 0.0
        n_val = 0
        val_preds_list = []
        val_true_list = []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                    loss = criterion(logits, labels)
                bs = len(labels)
                val_loss_sum += float(loss.item()) * bs
                n_val += bs
                val_preds_list.append(logits.argmax(dim=-1).cpu().numpy())
                val_true_list.append(labels.cpu().numpy())

        val_loss = val_loss_sum / n_val
        val_preds = np.concatenate(val_preds_list)
        val_true = np.concatenate(val_true_list)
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
        print(
            f"  [{display_name}] Epoch {epoch}/{max_epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_f1={val_f1:.4f} val_acc={val_acc:.4f}",
            flush=True,
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_no_improve = 0
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  [{display_name}] Early stopping triggered at epoch {epoch}.", flush=True)
                break

    train_time_sec = round(time.perf_counter() - t0, 2)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if use_amp
        else 0.0
    )
    disk_size_mb = _dir_size_mb(save_dir)

    # Release GPU memory before next transformer run
    del model, optimizer, scheduler, scaler
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()

    return {
        "model_key": model_key,
        "model_name": display_name,
        "total_params": param_stats["total"],
        "trainable_params": param_stats["trainable"],
        "trainable_pct": param_stats["trainable_pct"],
        "best_val_f1": round(best_val_f1, 5),
        "train_time_sec": train_time_sec,
        "peak_vram_mb": peak_vram_mb,
        "disk_size_mb": disk_size_mb,
        "history": history,
    }


def run_transformers(download_only: bool = False) -> dict[str, Any] | None:
    """Download roberta-base locally (if needed) and train Full FT + LoRA models."""
    ensure_dirs()
    if download_only:
        path = download_roberta_base_cache()
        print(f"Cached roberta-base locally at: {path}")
        return None

    if not (ROBERTA_BASE_CACHE_DIR / "config.json").exists():
        download_roberta_base_cache()

    tokenizer = AutoTokenizer.from_pretrained(str(ROBERTA_BASE_CACHE_DIR), local_files_only=True)
    train_df = pd.read_csv(SPLITS_DIR / "train.csv")
    val_df = pd.read_csv(SPLITS_DIR / "val.csv")

    train_enc = tokenizer(
        train_df["headline"].fillna("").tolist(),
        padding="max_length",
        truncation=True,
        max_length=MAX_SEQ_LEN,
        return_tensors="pt",
    )
    val_enc = tokenizer(
        val_df["headline"].fillna("").tolist(),
        padding="max_length",
        truncation=True,
        max_length=MAX_SEQ_LEN,
        return_tensors="pt",
    )

    train_ds = EncodedHeadlineDataset(train_enc, train_df["label"].tolist())
    val_ds = EncodedHeadlineDataset(val_enc, val_df["label"].tolist())

    gen = torch.Generator().manual_seed(SEED)
    train_loader_full = DataLoader(train_ds, batch_size=32, shuffle=True, generator=gen, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, pin_memory=True)

    print("[1/2] Training RoBERTa-base (Full Fine-Tuning)...", flush=True)
    full_model = build_roberta_full_ft(ROBERTA_BASE_CACHE_DIR, local_files_only=True)
    full_res = _train_single_transformer(
        model_key="roberta_full_ft",
        display_name="RoBERTa Full FT",
        model=full_model,
        tokenizer=tokenizer,
        train_loader=train_loader_full,
        val_loader=val_loader,
        save_dir=CHECKPOINTS_DIR / "roberta_full_ft",
        lr=2e-5,
        max_epochs=4,
        patience=2,
    )

    gen2 = torch.Generator().manual_seed(SEED)
    train_loader_lora = DataLoader(train_ds, batch_size=32, shuffle=True, generator=gen2, pin_memory=True)

    print("[2/2] Training RoBERTa-base + LoRA (r=8, alpha=16, query/value)...", flush=True)
    lora_model = build_roberta_lora(
        ROBERTA_BASE_CACHE_DIR,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["query", "value"],
        local_files_only=True,
    )
    lora_res = _train_single_transformer(
        model_key="roberta_lora",
        display_name="RoBERTa + LoRA",
        model=lora_model,
        tokenizer=tokenizer,
        train_loader=train_loader_lora,
        val_loader=val_loader,
        save_dir=CHECKPOINTS_DIR / "roberta_lora",
        lr=2e-4,
        max_epochs=5,
        patience=2,
    )

    results = {
        "roberta_full_ft": full_res,
        "roberta_lora": lora_res,
    }
    (METRICS_DIR / "transformers_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for res in results.values():
        print(
            f"  -> {res['model_name']}: val_F1={res['best_val_f1']:.4f}, "
            f"trainable={res['trainable_params']:,} ({res['trainable_pct']}%), "
            f"time={res['train_time_sec']}s, peak_vram={res['peak_vram_mb']}MB, "
            f"disk={res['disk_size_mb']}MB",
            flush=True,
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    run_transformers(download_only=args.download_only)
