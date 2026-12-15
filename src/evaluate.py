"""Unified offline test-set evaluation, error analysis, and 300-DPI figure generation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from src.config import (
    CHECKPOINTS_DIR,
    FIGURES_DIR,
    MAX_SEQ_LEN,
    METRICS_DIR,
    ROBERTA_BASE_CACHE_DIR,
    SPLITS_DIR,
    ensure_dirs,
    get_device,
)
from src.datasets import HeadlineSequenceDataset, collate_sequence_batch
from src.models.bilstm import load_bilstm_checkpoint
from src.models.mlp import load_mlp_bundle, predict_mlp
from src.models.transformer_utils import load_local_roberta_full_ft, load_local_roberta_lora

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
    }
)


def compute_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    """Compute standardized binary classification metrics on probabilities."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 5),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "confusion_matrix": cm.tolist(),
    }


def _eval_sequence_probs(
    checkpoint_dir: Path,
    with_attention: bool,
    texts: list[str],
    labels: list[int],
    device: torch.device,
) -> tuple[np.ndarray, float]:
    model, vocab = load_bilstm_checkpoint(checkpoint_dir, with_attention=with_attention, device=device)
    probs = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    ds = HeadlineSequenceDataset(texts, labels, vocab, max_len=MAX_SEQ_LEN)
    loader = DataLoader(ds, batch_size=128, shuffle=False, collate_fn=collate_sequence_batch)
    with torch.no_grad():
        for input_ids, lengths, _ in loader:
            out = model(input_ids.to(device), lengths.to(device))
            logits = out[0] if with_attention else out
            probs.append(torch.sigmoid(logits).cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(len(texts), 1)
    return np.concatenate(probs), round(elapsed_ms, 4)


def _eval_roberta_probs(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, float]:
    use_amp = device.type == "cuda"
    probs = []
    if use_amp:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=MAX_SEQ_LEN,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    if use_amp:
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(len(texts), 1)
    return np.concatenate(probs), round(elapsed_ms, 4)


def build_error_analysis(
    df_test: pd.DataFrame,
    model_probs: dict[str, np.ndarray],
    top_k: int = 12,
) -> dict[str, Any]:
    """Extract top-confidence FP/FN errors and cross-model disagreements."""
    y_true = df_test["label"].to_numpy(dtype=int)
    headlines = df_test["headline"].tolist()

    ref_name = "RoBERTa Full FT" if "RoBERTa Full FT" in model_probs else next(iter(model_probs))
    ref_probs = np.asarray(model_probs[ref_name], dtype=float)

    def _row_dict(idx: int) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "index": int(idx),
            "headline": str(headlines[idx]),
            "true_label": int(y_true[idx]),
            "probs": {name: round(float(p[idx]), 4) for name, p in model_probs.items()},
        }
        return entry

    fp_indices = [i for i in range(len(y_true)) if y_true[i] == 0 and ref_probs[i] >= 0.5]
    fp_indices.sort(key=lambda i: ref_probs[i], reverse=True)

    fn_indices = [i for i in range(len(y_true)) if y_true[i] == 1 and ref_probs[i] < 0.5]
    fn_indices.sort(key=lambda i: ref_probs[i])

    mlp_wrong_deep_right = []
    if "MLP (TF-IDF)" in model_probs and "RoBERTa Full FT" in model_probs:
        mlp_p = model_probs["MLP (TF-IDF)"]
        attn_p = model_probs.get("BiLSTM + Attention", ref_probs)
        for i in range(len(y_true)):
            mlp_pred = int(mlp_p[i] >= 0.5)
            ref_pred = int(ref_probs[i] >= 0.5)
            attn_pred = int(attn_p[i] >= 0.5)
            if mlp_pred != y_true[i] and ref_pred == y_true[i] and attn_pred == y_true[i]:
                mlp_wrong_deep_right.append(i)
        mlp_wrong_deep_right.sort(key=lambda i: abs(ref_probs[i] - mlp_p[i]), reverse=True)

    ft_vs_lora = []
    if "RoBERTa Full FT" in model_probs and "RoBERTa + LoRA" in model_probs:
        ft_p = model_probs["RoBERTa Full FT"]
        lora_p = model_probs["RoBERTa + LoRA"]
        for i in range(len(y_true)):
            if int(ft_p[i] >= 0.5) != int(lora_p[i] >= 0.5):
                ft_vs_lora.append(i)
        ft_vs_lora.sort(key=lambda i: abs(ft_p[i] - lora_p[i]), reverse=True)

    return {
        "reference_model": ref_name,
        "summary_counts": {
            "total_test": int(len(y_true)),
            "ref_false_positives": int(len(fp_indices)),
            "ref_false_negatives": int(len(fn_indices)),
            "mlp_wrong_deep_right_count": int(len(mlp_wrong_deep_right)),
            "full_ft_vs_lora_disagreement_count": int(len(ft_vs_lora)),
        },
        "top_false_positives": [_row_dict(i) for i in fp_indices[:top_k]],
        "top_false_negatives": [_row_dict(i) for i in fn_indices[:top_k]],
        "mlp_wrong_deep_right": [_row_dict(i) for i in mlp_wrong_deep_right[:top_k]],
        "full_ft_vs_lora_disagreements": [_row_dict(i) for i in ft_vs_lora[:top_k]],
    }


def generate_all_figures(
    eda: dict[str, Any],
    train_val_test_df: pd.DataFrame,
    ablation: dict[str, Any],
    comparison_rows: list[dict[str, Any]],
    histories: dict[str, list[dict[str, float]]],
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate 5 publication-quality 300-DPI PNG charts for report and slides."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    palette = ["#64748B", "#0EA5E9", "#14B8A6", "#F59E0B", "#1E3A8A"]

    # 1. EDA: Class balance & word length distribution
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    clean_counts = eda["cleaning"]["clean_class_counts"]
    c0, c1 = int(clean_counts["0"]), int(clean_counts["1"])
    total = c0 + c1
    bars = axes[0].bar(
        ["Ciddi Haber\n(HuffPost)", "İronik Başlık\n(TheOnion)"],
        [c0, c1],
        color=["#0EA5E9", "#F97316"],
        width=0.52,
        edgecolor="#1E293B",
        linewidth=0.8,
    )
    for bar, cnt in zip(bars, [c0, c1]):
        pct = 100.0 * cnt / total
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 350,
            f"{cnt:,}\n(%{pct:.1f})",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#0F172A",
        )
    axes[0].set_ylim(0, max(c0, c1) * 1.18)
    axes[0].set_ylabel("Başlık Sayısı")
    axes[0].set_title("Temizlenmiş Veri Seti Sınıf Dağılımı (N = 28.503)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    word_lens_0 = train_val_test_df.loc[train_val_test_df["label"] == 0, "headline"].str.split().str.len()
    word_lens_1 = train_val_test_df.loc[train_val_test_df["label"] == 1, "headline"].str.split().str.len()
    bins = np.arange(0, 32, 1)
    axes[1].hist(word_lens_0.clip(upper=30), bins=bins, alpha=0.62, color="#0EA5E9", label=f"Ciddi (ort={word_lens_0.mean():.1f})")
    axes[1].hist(word_lens_1.clip(upper=30), bins=bins, alpha=0.62, color="#F97316", label=f"İronik (ort={word_lens_1.mean():.1f})")
    axes[1].set_xlabel("Başlık Kelime Uzunluğu (30+ kırpılmış görünüm)")
    axes[1].set_ylabel("Frekans")
    axes[1].set_title("Sınıflara Göre Başlık Uzunluğu Dağılımı")
    axes[1].legend(frameon=True, facecolor="white")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    p1 = figures_dir / "eda_class_and_length.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Training & Validation Loss / Macro-F1 curves
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=300)
    curve_colors = {
        "MLP (TF-IDF)": "#64748B",
        "BiLSTM": "#0EA5E9",
        "BiLSTM + Attention": "#14B8A6",
        "RoBERTa + LoRA": "#F59E0B",
        "RoBERTa Full FT": "#1E3A8A",
    }
    for name, hist in histories.items():
        epochs = [h["epoch"] for h in hist]
        val_losses = [h["val_loss"] for h in hist]
        val_f1s = [h["val_f1"] * 100 for h in hist]
        color = curve_colors.get(name, "#334155")
        lw = 2.6 if "RoBERTa" in name or "Attention" in name else 1.8
        axes[0].plot(epochs, val_losses, marker="o", markersize=4.5, linewidth=lw, label=name, color=color)
        axes[1].plot(epochs, val_f1s, marker="o", markersize=4.5, linewidth=lw, label=name, color=color)

    axes[0].set_title("Doğrulama Kaybı (Validation Loss) Eğrileri")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Kayıp (Loss)")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.5, frameon=True, facecolor="white")

    axes[1].set_title("Doğrulama Makro-F1 (%) Gelişimi")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Makro-F1 (%)")
    axes[1].set_ylim(78, 96)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.5, frameon=True, facecolor="white", loc="lower right")

    plt.tight_layout()
    p2 = figures_dir / "training_curves.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. 5-Model Test Comparison + Preprocessing Ablation inset
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    names = [r["model_name"] for r in comparison_rows]
    x = np.arange(len(names))
    w = 0.26
    acc_vals = [r["accuracy"] * 100 for r in comparison_rows]
    f1_vals = [r["macro_f1"] * 100 for r in comparison_rows]
    auc_vals = [r["roc_auc"] * 100 for r in comparison_rows]

    b1 = ax.bar(x - w, acc_vals, width=w, label="Doğruluk (%)", color="#0EA5E9", edgecolor="#0F172A", linewidth=0.6)
    b2 = ax.bar(x, f1_vals, width=w, label="Makro-F1 (%)", color="#1E3A8A", edgecolor="#0F172A", linewidth=0.6)
    b3 = ax.bar(x + w, auc_vals, width=w, label="ROC-AUC (%)", color="#14B8A6", edgecolor="#0F172A", linewidth=0.6)

    for bars_grp in (b1, b2, b3):
        for bar in bars_grp:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.35,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="#0F172A",
            )

    aggr_f1 = ablation["aggressive_cleaning"]["test_macro_f1"] * 100
    trad_f1 = ablation["sarcasm_aware_cleaning"]["test_macro_f1"] * 100
    ax.axhline(aggr_f1, color="#EF4444", linestyle="--", linewidth=1.4, label=f"MLP Agresif Temizlik Ablasyonu ({aggr_f1:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5, fontweight="bold")
    ax.set_ylim(75, 101.5)
    ax.set_ylabel("Skor (%)")
    ax.set_title("5 Modelin Test Seti Performans Karşılaştırması (N = 4.276)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=2, fontsize=8.5, frameon=True, facecolor="white", loc="lower right")

    plt.tight_layout()
    p3 = figures_dir / "model_comparison.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # 4. LoRA Efficiency Pareto & Full FT vs LoRA Resource Chart
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=300)
    for idx, r in enumerate(comparison_rows):
        tp = r["trainable_params"]
        f1_pct = r["macro_f1"] * 100
        disk_mb = max(r["disk_size_mb"], 4.0)
        size = 110 + min(disk_mb, 480) * 1.1
        axes[0].scatter(
            tp,
            f1_pct,
            s=size,
            color=palette[idx % len(palette)],
            edgecolor="#0F172A",
            linewidth=1.1,
            alpha=0.88,
            zorder=4,
        )
        offset_y = 0.65
        offset_x = 1.0
        ha = "center"
        if r["model_key"] == "roberta_full_ft":
            ha = "right"
            offset_x = 0.72
            offset_y = -0.25
        elif r["model_key"] == "roberta_lora":
            ha = "left"
            offset_x = 1.25
            offset_y = -0.15
        elif r["model_key"] == "bilstm":
            ha = "center"
            offset_x = 1.0
            offset_y = -1.25
        elif r["model_key"] == "bilstm_attention":
            ha = "right"
            offset_x = 0.88
            offset_y = 0.80
        elif r["model_key"] == "mlp":
            ha = "left"
            offset_x = 1.22
            offset_y = -0.15
        axes[0].text(
            tp * offset_x,
            f1_pct + offset_y,
            f"{r['model_name']}\n(%{f1_pct:.2f}, {r['disk_size_mb']:.1f} MB)",
            fontsize=8.2,
            fontweight="bold",
            ha=ha,
            color="#0F172A",
        )
    axes[0].set_xscale("log")
    axes[0].set_xlim(4e5, 3e8)
    axes[0].set_ylim(84.5, 95.5)
    axes[0].set_xlabel("Eğitilebilir Parametre Sayısı (Log Ölçek)")
    axes[0].set_ylabel("Test Makro-F1 (%)")
    axes[0].set_title("Verimlilik Sınırı: Başarım vs Eğitilebilir Parametre & Disk")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.35)

    ft_row = next(r for r in comparison_rows if r["model_key"] == "roberta_full_ft")
    lora_row = next(r for r in comparison_rows if r["model_key"] == "roberta_lora")
    metrics_labels = ["Eğitilebilir\nParametre", "Disk Boyutu\n(MB)", "Eğitim Süresi\n(sn)", "Tepe VRAM\n(MB)"]
    ft_norm = [100.0, 100.0, 100.0, 100.0]
    lora_norm = [
        100.0 * lora_row["trainable_params"] / ft_row["trainable_params"],
        100.0 * lora_row["disk_size_mb"] / ft_row["disk_size_mb"],
        100.0 * lora_row["train_time_sec"] / ft_row["train_time_sec"],
        100.0 * lora_row["peak_vram_mb"] / ft_row["peak_vram_mb"],
    ]
    ft_raw_lbls = [
        f"{ft_row['trainable_params']/1e6:.1f}M",
        f"{ft_row['disk_size_mb']:.1f} MB",
        f"{ft_row['train_time_sec']:.0f}s",
        f"{ft_row['peak_vram_mb']:.0f} MB",
    ]
    lora_raw_lbls = [
        f"{lora_row['trainable_params']/1e3:.0f}K (%{lora_row['trainable_pct']:.2f})",
        f"{lora_row['disk_size_mb']:.1f} MB",
        f"{lora_row['train_time_sec']:.0f}s",
        f"{lora_row['peak_vram_mb']:.0f} MB",
    ]
    y_pos = np.arange(len(metrics_labels))
    h = 0.34
    axes[1].barh(y_pos + h / 2, ft_norm, height=h, color="#1E3A8A", label="RoBERTa Full FT (%100 ref)")
    axes[1].barh(y_pos - h / 2, lora_norm, height=h, color="#F59E0B", label="RoBERTa + LoRA")
    for i in range(len(metrics_labels)):
        axes[1].text(ft_norm[i] + 1.5, y_pos[i] + h / 2, ft_raw_lbls[i], va="center", fontsize=8.3, color="#1E3A8A", fontweight="bold")
        axes[1].text(lora_norm[i] + 1.5, y_pos[i] - h / 2, lora_raw_lbls[i], va="center", fontsize=8.3, color="#B45309", fontweight="bold")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(metrics_labels, fontsize=9, fontweight="bold")
    axes[1].set_xlim(0, 138)
    axes[1].set_xlabel("Full FT'ye Göre Göreceli Kaynak Kullanımı (%)")
    axes[1].set_title("RoBERTa Full FT vs LoRA Kaynak Tasarrufu")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)
    axes[1].legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white")

    plt.tight_layout()
    p4 = figures_dir / "lora_efficiency.png"
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Confusion Matrices (All 5 models in symmetric 3+2 GridSpec layout)
    selected_keys = ["mlp", "bilstm", "bilstm_attention", "roberta_lora", "roberta_full_ft"]
    row_by_key = {r["model_key"]: r for r in comparison_rows}
    fig = plt.figure(figsize=(13.2, 7.8), dpi=300)
    gs = fig.add_gridspec(2, 6, hspace=0.42, wspace=0.55)
    grid_positions = [
        gs[0, 0:2],  # MLP
        gs[0, 2:4],  # BiLSTM
        gs[0, 4:6],  # BiLSTM + Attention
        gs[1, 1:3],  # RoBERTa + LoRA (centered)
        gs[1, 3:5],  # RoBERTa Full FT (centered)
    ]
    for spec, key in zip(grid_positions, selected_keys):
        ax = fig.add_subplot(spec)
        r = row_by_key[key]
        cm = np.array(r["confusion_matrix"])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        annot = np.array([[f"{cm[i, j]:,}\n(%{cm_pct[i, j]:.1f})" for j in range(2)] for i in range(2)])
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Ciddi (0)", "İronik (1)"],
            yticklabels=["Ciddi (0)", "İronik (1)"],
            annot_kws={"size": 10, "weight": "bold"},
            linewidths=0.8,
            linecolor="#CBD5E1",
        )
        ax.set_title(f"{r['model_name']}\nTest F1: %{r['macro_f1']*100:.2f} | Acc: %{r['accuracy']*100:.2f}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Tahmin Edilen", fontsize=9.5)
        ax.set_ylabel("Gerçek Etiket", fontsize=9.5)

    fig.suptitle(
        "5 Mimarinin Saklı Test Seti Karmaşıklık Matrisleri (N = 4.276)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    p5 = figures_dir / "confusion_matrices.png"
    fig.savefig(p5, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p5)

    return saved_paths


def run_evaluation() -> dict[str, Any]:
    """Evaluate all 5 saved models offline on held-out test.csv, run error analysis, and export figures."""
    ensure_dirs()
    device = get_device()
    train_df = pd.read_csv(SPLITS_DIR / "train.csv")
    val_df = pd.read_csv(SPLITS_DIR / "val.csv")
    test_df = pd.read_csv(SPLITS_DIR / "test.csv")
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    eda = json.loads((METRICS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    ablation = json.loads((METRICS_DIR / "preprocessing_ablation.json").read_text(encoding="utf-8"))
    baselines_meta = json.loads((METRICS_DIR / "baselines_results.json").read_text(encoding="utf-8"))
    transformers_meta = json.loads((METRICS_DIR / "transformers_results.json").read_text(encoding="utf-8"))

    y_test = test_df["label"].to_numpy(dtype=int)
    trad_texts = test_df["headline_trad"].fillna("").tolist()
    raw_texts = test_df["headline"].fillna("").tolist()

    model_probs: dict[str, np.ndarray] = {}
    comparison_rows: list[dict[str, Any]] = []
    histories: dict[str, list[dict[str, float]]] = {}

    # 1. MLP (TF-IDF)
    mlp_bundle = load_mlp_bundle(CHECKPOINTS_DIR / "mlp", device=device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    mlp_probs = predict_mlp(mlp_bundle, trad_texts, already_preprocessed=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    mlp_ms = round((time.perf_counter() - t0) * 1000.0 / len(trad_texts), 4)
    mlp_metrics = compute_classification_metrics(y_test, mlp_probs)
    model_probs["MLP (TF-IDF)"] = mlp_probs
    m_meta = baselines_meta["mlp"]
    histories["MLP (TF-IDF)"] = m_meta["history"]
    comparison_rows.append(
        {
            "model_key": "mlp",
            "model_name": "MLP (TF-IDF)",
            **mlp_metrics,
            "val_macro_f1": m_meta["best_val_f1"],
            "total_params": m_meta["total_params"],
            "trainable_params": m_meta["trainable_params"],
            "trainable_pct": m_meta["trainable_pct"],
            "train_time_sec": m_meta["train_time_sec"],
            "peak_vram_mb": m_meta["peak_vram_mb"],
            "disk_size_mb": m_meta["disk_size_mb"],
            "latency_ms_per_sample": mlp_ms,
        }
    )

    # 2. BiLSTM
    bilstm_probs, bilstm_ms = _eval_sequence_probs(
        CHECKPOINTS_DIR / "bilstm", with_attention=False, texts=trad_texts, labels=y_test.tolist(), device=device
    )
    bilstm_metrics = compute_classification_metrics(y_test, bilstm_probs)
    model_probs["BiLSTM"] = bilstm_probs
    b_meta = baselines_meta["bilstm"]
    histories["BiLSTM"] = b_meta["history"]
    comparison_rows.append(
        {
            "model_key": "bilstm",
            "model_name": "BiLSTM",
            **bilstm_metrics,
            "val_macro_f1": b_meta["best_val_f1"],
            "total_params": b_meta["total_params"],
            "trainable_params": b_meta["trainable_params"],
            "trainable_pct": b_meta["trainable_pct"],
            "train_time_sec": b_meta["train_time_sec"],
            "peak_vram_mb": b_meta["peak_vram_mb"],
            "disk_size_mb": b_meta["disk_size_mb"],
            "latency_ms_per_sample": bilstm_ms,
        }
    )

    # 3. BiLSTM + Additive Self-Attention
    attn_probs, attn_ms = _eval_sequence_probs(
        CHECKPOINTS_DIR / "bilstm_attention",
        with_attention=True,
        texts=trad_texts,
        labels=y_test.tolist(),
        device=device,
    )
    attn_metrics = compute_classification_metrics(y_test, attn_probs)
    model_probs["BiLSTM + Attention"] = attn_probs
    a_meta = baselines_meta["bilstm_attention"]
    histories["BiLSTM + Attention"] = a_meta["history"]
    comparison_rows.append(
        {
            "model_key": "bilstm_attention",
            "model_name": "BiLSTM + Attention",
            **attn_metrics,
            "val_macro_f1": a_meta["best_val_f1"],
            "total_params": a_meta["total_params"],
            "trainable_params": a_meta["trainable_params"],
            "trainable_pct": a_meta["trainable_pct"],
            "train_time_sec": a_meta["train_time_sec"],
            "peak_vram_mb": a_meta["peak_vram_mb"],
            "disk_size_mb": a_meta["disk_size_mb"],
            "latency_ms_per_sample": attn_ms,
        }
    )

    # 4. RoBERTa + LoRA
    lora_model, lora_tok = load_local_roberta_lora(
        CHECKPOINTS_DIR / "roberta_lora",
        base_model_dir=ROBERTA_BASE_CACHE_DIR,
        device=device,
        for_attention=False,
    )
    lora_probs, lora_ms = _eval_roberta_probs(lora_model, lora_tok, raw_texts, device=device)
    del lora_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    lora_metrics = compute_classification_metrics(y_test, lora_probs)
    model_probs["RoBERTa + LoRA"] = lora_probs
    l_meta = transformers_meta["roberta_lora"]
    histories["RoBERTa + LoRA"] = l_meta["history"]
    comparison_rows.append(
        {
            "model_key": "roberta_lora",
            "model_name": "RoBERTa + LoRA",
            **lora_metrics,
            "val_macro_f1": l_meta["best_val_f1"],
            "total_params": l_meta["total_params"],
            "trainable_params": l_meta["trainable_params"],
            "trainable_pct": l_meta["trainable_pct"],
            "train_time_sec": l_meta["train_time_sec"],
            "peak_vram_mb": l_meta["peak_vram_mb"],
            "disk_size_mb": l_meta["disk_size_mb"],
            "latency_ms_per_sample": lora_ms,
        }
    )

    # 5. RoBERTa Full FT
    ft_model, ft_tok = load_local_roberta_full_ft(
        CHECKPOINTS_DIR / "roberta_full_ft",
        device=device,
        for_attention=False,
    )
    ft_probs, ft_ms = _eval_roberta_probs(ft_model, ft_tok, raw_texts, device=device)
    del ft_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    ft_metrics = compute_classification_metrics(y_test, ft_probs)
    model_probs["RoBERTa Full FT"] = ft_probs
    f_meta = transformers_meta["roberta_full_ft"]
    histories["RoBERTa Full FT"] = f_meta["history"]
    comparison_rows.append(
        {
            "model_key": "roberta_full_ft",
            "model_name": "RoBERTa Full FT",
            **ft_metrics,
            "val_macro_f1": f_meta["best_val_f1"],
            "total_params": f_meta["total_params"],
            "trainable_params": f_meta["trainable_params"],
            "trainable_pct": f_meta["trainable_pct"],
            "train_time_sec": f_meta["train_time_sec"],
            "peak_vram_mb": f_meta["peak_vram_mb"],
            "disk_size_mb": f_meta["disk_size_mb"],
            "latency_ms_per_sample": ft_ms,
        }
    )

    final_payload = {
        "test_rows": int(len(test_df)),
        "preprocessing_ablation": ablation,
        "models": comparison_rows,
    }
    (METRICS_DIR / "final_comparison.json").write_text(
        json.dumps(final_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame(
        [{k: v for k, v in r.items() if k != "confusion_matrix"} for r in comparison_rows]
    ).to_csv(METRICS_DIR / "final_comparison.csv", index=False)

    error_analysis = build_error_analysis(test_df, model_probs, top_k=12)
    (METRICS_DIR / "error_analysis.json").write_text(
        json.dumps(error_analysis, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    figs = generate_all_figures(eda, all_df, ablation, comparison_rows, histories, FIGURES_DIR)

    print("\n=== HELD-OUT TEST SET COMPARISON (N = 4,276) ===")
    for r in comparison_rows:
        print(
            f"{r['model_name']:20s} | Acc={r['accuracy']*100:5.2f}% | F1={r['macro_f1']*100:5.2f}% | "
            f"AUC={r['roc_auc']*100:5.2f}% | Trainable={r['trainable_params']:>11,} ({r['trainable_pct']:6.2f}%) | "
            f"Disk={r['disk_size_mb']:6.2f}MB | Latency={r['latency_ms_per_sample']:.3f}ms"
        )
    print(f"Error analysis summary: {json.dumps(error_analysis['summary_counts'])}")
    print(f"Generated {len(figs)} figures in {FIGURES_DIR}")
    return final_payload


if __name__ == "__main__":
    run_evaluation()
