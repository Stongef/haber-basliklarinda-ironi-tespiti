"""Offline 3-tab Gradio live demo for News Headline Sarcasm Detection."""

from __future__ import annotations

import argparse
import html
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.config import (
    CHECKPOINTS_DIR,
    FIGURES_DIR,
    MAX_SEQ_LEN,
    METRICS_DIR,
    ROBERTA_BASE_CACHE_DIR,
    get_device,
)
from src.data_prep import preprocess_transformer
from src.models.bilstm import load_bilstm_checkpoint, predict_bilstm, predict_bilstm_attention
from src.models.mlp import load_mlp_bundle, predict_mlp
from src.models.transformer_utils import (
    load_local_roberta_full_ft,
    load_local_roberta_lora,
    predict_roberta_with_attention,
)

CURATED_EXAMPLES = [
    ["area man passionate defender of what he imagines constitution to be"],
    ["breaking: can anyone ever truly know anything? what is the truth?"],
    ["we tested the new 'tearless' onions to see if they really work"],
    ["nation's dogs vow to keep barking at nothing until demands are met"],
    ["scientists discover high levels of microplastics in deep ocean trenches"],
    ["pope francis thinks you spend too much time on facebook"],
]


def validate_headline_input(text: str | None) -> tuple[bool, str]:
    """Validate user headline input and return (is_valid, turkish_error_message)."""
    if text is None or not isinstance(text, str) or not text.strip():
        return False, "Lütfen analiz etmek için boş olmayan bir İngilizce haber başlığı veya cümle girin."
    return True, ""


def render_attention_html(
    tokens: list[str],
    weights: list[float],
    title: str,
) -> str:
    """Render HTML-escaped token attention heatmap with warm intensity shading."""
    if not tokens:
        return f"<div style='padding:10px;'><b>{html.escape(title)}</b>: Gösterilecek token yok.</div>"
    max_w = max(weights) if weights else 1.0
    max_w = max(max_w, 1e-6)

    spans = []
    for tok, w in zip(tokens, weights):
        norm = min(max(w / max_w, 0.0), 1.0)
        alpha = 0.08 + 0.72 * norm
        text_color = "#FFFFFF" if norm > 0.65 else "#0F172A"
        safe_tok = html.escape(str(tok))
        spans.append(
            f"<span title='Ağırlık: {w:.3f}' style='"
            f"display:inline-block;margin:3px 2px;padding:4px 7px;border-radius:6px;"
            f"background:rgba(234,88,12,{alpha:.3f});color:{text_color};"
            f"font-family:Segoe UI,Arial,sans-serif;font-size:15px;font-weight:600;"
            f"border:1px solid rgba(154,52,18,0.22);'>"
            f"{safe_tok} <small style='opacity:0.8;font-size:11px;'>({w*100:.0f}%)</small></span>"
        )

    return (
        "<div style='background:#F8FAFC;border:1px solid #CBD5E1;border-radius:10px;padding:12px 14px;margin-bottom:10px;'>"
        f"<div style='font-size:13px;font-weight:700;color:#1E3A8A;margin-bottom:8px;'>{html.escape(title)}</div>"
        f"<div style='line-height:2.1;'>{''.join(spans)}</div>"
        "</div>"
    )


class DemoEngine:
    """Strictly offline multi-model inference engine for the 14th-week live demo."""

    def __init__(self, device: torch.device | None = None) -> None:
        self.device = device or get_device()
        self.mlp_bundle = load_mlp_bundle(CHECKPOINTS_DIR / "mlp", device=self.device)
        self.bilstm_model, self.bilstm_vocab = load_bilstm_checkpoint(
            CHECKPOINTS_DIR / "bilstm", with_attention=False, device=self.device
        )
        self.bilstm_attn_model, self.vocab = load_bilstm_checkpoint(
            CHECKPOINTS_DIR / "bilstm_attention", with_attention=True, device=self.device
        )
        self.roberta_lora_model, self.lora_tok = load_local_roberta_lora(
            CHECKPOINTS_DIR / "roberta_lora",
            base_model_dir=ROBERTA_BASE_CACHE_DIR,
            device=self.device,
            for_attention=True,
        )
        self.roberta_ft_model, self.ft_tok = load_local_roberta_full_ft(
            CHECKPOINTS_DIR / "roberta_full_ft",
            device=self.device,
            for_attention=True,
        )

    def predict(self, headline: str, include_mlp: bool = True) -> dict[str, Any]:
        """Run all local models on a single headline with truncation and latency timing."""
        ok, err = validate_headline_input(headline)
        if not ok:
            return {"ok": False, "error": err}

        clean_text = preprocess_transformer(headline)
        word_count = len(clean_text.split())
        truncated_note = (
            f"Not: Girdi {word_count} kelime içerdiği için modellerin maksimum uzunluğuna ({MAX_SEQ_LEN} token) kırpıldı."
            if word_count > MAX_SEQ_LEN
            else ""
        )

        rows: list[dict[str, Any]] = []

        # 1. RoBERTa Full FT
        t0 = time.perf_counter()
        ft_res = predict_roberta_with_attention(
            self.roberta_ft_model, self.ft_tok, [clean_text], device=self.device, max_len=MAX_SEQ_LEN
        )[0]
        ft_ms = (time.perf_counter() - t0) * 1000.0
        rows.append(
            {
                "Model": "RoBERTa Full FT (124.6M - %100)",
                "Tahmin": "İronik (Sarcastic)" if ft_res["label"] == 1 else "Ciddi Haber (Non-Sarcastic)",
                "İroni Olasılığı (%)": round(ft_res["prob"] * 100, 2),
                "Süre (ms)": round(ft_ms, 2),
            }
        )

        # 2. RoBERTa + LoRA
        t0 = time.perf_counter()
        lora_res = predict_roberta_with_attention(
            self.roberta_lora_model, self.lora_tok, [clean_text], device=self.device, max_len=MAX_SEQ_LEN
        )[0]
        lora_ms = (time.perf_counter() - t0) * 1000.0
        rows.append(
            {
                "Model": "RoBERTa + LoRA (887K - %0.71)",
                "Tahmin": "İronik (Sarcastic)" if lora_res["label"] == 1 else "Ciddi Haber (Non-Sarcastic)",
                "İroni Olasılığı (%)": round(lora_res["prob"] * 100, 2),
                "Süre (ms)": round(lora_ms, 2),
            }
        )

        # 3. Custom BiLSTM + Additive Self-Attention
        t0 = time.perf_counter()
        attn_res = predict_bilstm_attention(
            self.bilstm_attn_model, self.vocab, [clean_text], device=self.device, max_len=MAX_SEQ_LEN
        )[0]
        attn_ms = (time.perf_counter() - t0) * 1000.0
        rows.append(
            {
                "Model": "BiLSTM + Attention (Özel Mimari)",
                "Tahmin": "İronik (Sarcastic)" if attn_res["label"] == 1 else "Ciddi Haber (Non-Sarcastic)",
                "İroni Olasılığı (%)": round(attn_res["prob"] * 100, 2),
                "Süre (ms)": round(attn_ms, 2),
            }
        )

        # 4. From-scratch BiLSTM
        t0 = time.perf_counter()
        bilstm_res = predict_bilstm(
            self.bilstm_model, self.bilstm_vocab, [clean_text], device=self.device, max_len=MAX_SEQ_LEN
        )[0]
        bilstm_ms = (time.perf_counter() - t0) * 1000.0
        rows.append(
            {
                "Model": "BiLSTM (Sıfırdan 2 Katmanlı)",
                "Tahmin": "İronik (Sarcastic)" if bilstm_res["label"] == 1 else "Ciddi Haber (Non-Sarcastic)",
                "İroni Olasılığı (%)": round(bilstm_res["prob"] * 100, 2),
                "Süre (ms)": round(bilstm_ms, 2),
            }
        )

        # 5. Optional MLP baseline
        if include_mlp:
            t0 = time.perf_counter()
            mlp_prob = float(predict_mlp(self.mlp_bundle, [clean_text], already_preprocessed=False)[0])
            mlp_ms = (time.perf_counter() - t0) * 1000.0
            rows.append(
                {
                    "Model": "MLP (TF-IDF Temel Çizgi)",
                    "Tahmin": "İronik (Sarcastic)" if mlp_prob >= 0.5 else "Ciddi Haber (Non-Sarcastic)",
                    "İroni Olasılığı (%)": round(mlp_prob * 100, 2),
                    "Süre (ms)": round(mlp_ms, 2),
                }
            )

        bilstm_html = render_attention_html(
            attn_res["tokens"],
            attn_res["weights"],
            "Özel BiLSTM + Additive Self-Attention Kelime Dikkat Haritası (α_t)",
        )
        roberta_html = render_attention_html(
            ft_res["tokens"],
            ft_res["weights"],
            "RoBERTa Full FT Son Katman [CLS] Dikkat Haritası",
        )

        return {
            "ok": True,
            "error": "",
            "note": truncated_note,
            "table": pd.DataFrame(rows),
            "bilstm_attn": attn_res,
            "roberta_ft": ft_res,
            "roberta_lora": lora_res,
            "heatmap_html": bilstm_html + roberta_html,
            "summary_label": {
                "İronik (Sarcastic)": round(ft_res["prob"], 4),
                "Ciddi Haber (Non-Sarcastic)": round(1.0 - ft_res["prob"], 4),
            },
        }


def _build_demo_sample_figure(
    sample_headline: str,
    tokens: list[str],
    weights: list[float],
    df_preds: pd.DataFrame,
) -> plt.Figure:
    """Build the 2-panel Attention + 4-model confidence comparison figure cleanly."""
    fig, axes = plt.subplots(2, 1, figsize=(10.6, 5.4), dpi=300, gridspec_kw={"height_ratios": [1.18, 1.05]})
    fig.patch.set_facecolor("white")

    # Top: BiLSTM + Additive Self-Attention word weights bar chart
    x = range(len(tokens))
    max_w = max(weights) if weights else 1.0
    colors = [plt.cm.Oranges(0.28 + 0.68 * (w / max_w)) for w in weights]
    bars = axes[0].bar(x, [w * 100 for w in weights], color=colors, edgecolor="#7C2D12", linewidth=0.8)
    for bar, w in zip(bars, weights):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            w * 100 + 0.5,
            f"%{w*100:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#0F172A",
        )
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(tokens, fontsize=9.5, fontweight="bold", rotation=15, ha="right")
    axes[0].set_ylabel("Dikkat Ağırlığı (%)")
    axes[0].set_ylim(0, max(weights) * 100 * 1.25)
    axes[0].set_title(
        f'Canlı Demo Örneği — Özel BiLSTM+Attention Kelime Odak Haritası\nBaşlık: "{sample_headline}"',
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
    )
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Bottom: 5-model side-by-side confidence bars
    models = df_preds["Model"].tolist()
    probs = df_preds["İroni Olasılığı (%)"].tolist()
    palette = ["#1E3A8A", "#F59E0B", "#14B8A6", "#0EA5E9", "#64748B"]
    bar_colors = [palette[i % len(palette)] for i in range(len(models))]
    y_pos = range(len(models))
    hbars = axes[1].barh(y_pos, probs, color=bar_colors, height=0.58, edgecolor="#0F172A", linewidth=0.6)
    axes[1].axvline(50.0, color="#DC2626", linestyle="--", linewidth=1.3)
    label_y = len(models) - 1 + 0.48
    axes[1].text(
        51.5,
        label_y,
        "Karar Eşiği (%50)",
        color="#DC2626",
        fontsize=8.8,
        fontweight="bold",
        va="bottom",
    )
    for bar, p in zip(hbars, probs):
        axes[1].text(
            min(p + 1.4, 102),
            bar.get_y() + bar.get_height() / 2,
            f"%{p:.2f} İronik",
            va="center",
            fontsize=8.6,
            fontweight="bold",
        )
    axes[1].set_yticks(list(y_pos))
    axes[1].set_yticklabels(models, fontsize=8.8, fontweight="bold")
    axes[1].set_xlim(0, 122)
    axes[1].set_ylim(-0.55, label_y + 0.58)
    axes[1].set_xlabel("Tahmin Edilen İroni Olasılığı (%)")
    axes[1].set_title(f"Aynı Başlıkta {len(models)} Modelin Yan Yana Canlı Karşılaştırması", fontsize=10, fontweight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    return fig


def export_demo_attention_sample(engine: DemoEngine, out_path: Path | None = None) -> Path:
    """Export a crisp 300-DPI sample visualization of real model predictions and word attention for Slide 9."""
    target = out_path or (FIGURES_DIR / "demo_attention_sample.png")
    target.parent.mkdir(parents=True, exist_ok=True)
    sample_headline = "nation's dogs vow to keep barking at nothing until demands are met"
    res = engine.predict(sample_headline, include_mlp=True)
    assert res["ok"]

    fig = _build_demo_sample_figure(
        sample_headline,
        res["bilstm_attn"]["tokens"],
        res["bilstm_attn"]["weights"],
        res["table"],
    )
    fig.savefig(target, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return target


def _load_benchmark_dataframe() -> pd.DataFrame:
    comp_path = METRICS_DIR / "final_comparison.json"
    if not comp_path.exists():
        return pd.DataFrame()
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    rows = []
    for r in comp["models"]:
        rows.append(
            {
                "Model": r["model_name"],
                "Doğruluk (%)": round(r["accuracy"] * 100, 2),
                "Makro-F1 (%)": round(r["macro_f1"] * 100, 2),
                "ROC-AUC (%)": round(r["roc_auc"] * 100, 2),
                "Eğitilebilir Parametre": f"{r['trainable_params']:,} (%{r['trainable_pct']:.2f})",
                "Eğitim (sn)": r["train_time_sec"],
                "Tepe VRAM (MB)": r["peak_vram_mb"],
                "Disk (MB)": r["disk_size_mb"],
                "Gecikme (ms)": r["latency_ms_per_sample"],
            }
        )
    return pd.DataFrame(rows)


def _load_error_showcase_dataframe() -> pd.DataFrame:
    ea_path = METRICS_DIR / "error_analysis.json"
    if not ea_path.exists():
        return pd.DataFrame()
    ea = json.loads(ea_path.read_text(encoding="utf-8"))
    rows = []
    categories = [
        ("Yanlış Pozitif (Gerçek ama Absürt Haber)", ea["top_false_positives"][:4]),
        ("Yanlış Negatif (İnce/Kısa İroni)", ea["top_false_negatives"][:4]),
        ("MLP Yanıldı → Derin Modeller Bildi", ea["mlp_wrong_deep_right"][:4]),
        ("Full FT vs LoRA Anlaşmazlığı", ea["full_ft_vs_lora_disagreements"][:4]),
    ]
    for cat_name, items in categories:
        for item in items:
            p = item["probs"]
            rows.append(
                {
                    "Kategori": cat_name,
                    "Başlık": item["headline"],
                    "Gerçek": "İronik" if item["true_label"] == 1 else "Ciddi",
                    "MLP (%)": round(p.get("MLP (TF-IDF)", 0) * 100, 1),
                    "BiLSTM (%)": round(p.get("BiLSTM", 0) * 100, 1),
                    "BiLSTM+Attn (%)": round(p.get("BiLSTM + Attention", 0) * 100, 1),
                    "RoBERTa LoRA (%)": round(p.get("RoBERTa + LoRA", 0) * 100, 1),
                    "RoBERTa Full FT (%)": round(p.get("RoBERTa Full FT", 0) * 100, 1),
                }
            )
    return pd.DataFrame(rows)


def build_gradio_app(engine: DemoEngine) -> gr.Blocks:
    """Create the offline 3-tab Turkish Gradio web application."""
    bench_df = _load_benchmark_dataframe()
    error_df = _load_error_showcase_dataframe()

    with gr.Blocks(title="İroni / Kinaye Tespiti — Derin Öğrenme Canlı Demo", analytics_enabled=False) as demo:
        gr.Markdown(
            "# Haber Başlıklarında İroni / Kinaye (Sarcasm) Tespiti\n"
            "**Derin Öğrenme Dönem Projesi Canlı Demo Arayüzü** — "
            "Sıfırdan **BiLSTM + Additive Self-Attention**, **RoBERTa Full Fine-Tuning** ve **RoBERTa + LoRA** karşılaştırması *(Tamamen Çevrimdışı)*"
        )

        with gr.Tab("1. Canlı Tahmin & Model Karşılaştırması"):
            with gr.Row():
                headline_in = gr.Textbox(
                    label="İngilizce Haber Başlığı veya Cümle",
                    placeholder="Örn: Area man passionate defender of what he imagines constitution to be",
                    lines=2,
                )
            with gr.Row():
                include_mlp = gr.Checkbox(label="MLP (TF-IDF) temel çizgisini de göster", value=True)
                run_btn = gr.Button("Analiz Et", variant="primary")

            status_md = gr.Markdown("")
            with gr.Row():
                summary_lbl = gr.Label(label="RoBERTa Full FT Karar Güveni", num_top_classes=2, scale=1)
                pred_table = gr.Dataframe(label="Modellerin Yan Yana Karşılaştırması", interactive=False, scale=2)
            heatmap_out = gr.HTML(label="Kelime Bazlı Attention Isı Haritaları")

            gr.Examples(
                examples=CURATED_EXAMPLES,
                inputs=[headline_in],
                label="Tek Tıkla Test Örnekleri (Bariz İroni, Ciddi Haber, Absürt Gerçek Haber)",
            )

            def _on_predict(text: str, show_mlp: bool):
                res = engine.predict(text, include_mlp=show_mlp)
                if not res["ok"]:
                    return f"⚠️ **{res['error']}**", {}, pd.DataFrame(), ""
                note = f"ℹ️ {res['note']}" if res["note"] else "✅ Tüm yerel modeller çevrimdışı olarak çalıştırıldı."
                return note, res["summary_label"], res["table"], res["heatmap_html"]

            run_btn.click(
                fn=_on_predict,
                inputs=[headline_in, include_mlp],
                outputs=[status_md, summary_lbl, pred_table, heatmap_out],
            )
            headline_in.submit(
                fn=_on_predict,
                inputs=[headline_in, include_mlp],
                outputs=[status_md, summary_lbl, pred_table, heatmap_out],
            )

        with gr.Tab("2. Model Karşılaştırma & LoRA Verimliliği"):
            gr.Markdown("### Saklı Test Seti Performans & Kaynak Özeti (N = 4.276)")
            gr.Dataframe(value=bench_df, interactive=False)
            with gr.Row():
                if (FIGURES_DIR / "model_comparison.png").exists():
                    gr.Image(value=str(FIGURES_DIR / "model_comparison.png"), label="5 Model Performans Karşılaştırması")
                if (FIGURES_DIR / "lora_efficiency.png").exists():
                    gr.Image(value=str(FIGURES_DIR / "lora_efficiency.png"), label="RoBERTa Full FT vs LoRA Verimliliği")
            with gr.Row():
                if (FIGURES_DIR / "training_curves.png").exists():
                    gr.Image(value=str(FIGURES_DIR / "training_curves.png"), label="Eğitim / Doğrulama Eğrileri")
                if (FIGURES_DIR / "confusion_matrices.png").exists():
                    gr.Image(value=str(FIGURES_DIR / "confusion_matrices.png"), label="Karmaşıklık Matrisleri")

        with gr.Tab("3. Hata Analizi Vitrini"):
            gr.Markdown(
                "### Test Setinden Seçilmiş İlginç Hata ve Anlaşmazlık Vakaları\n"
                "Aşağıdaki örnekler, absürt gerçek haberlerin (*HuffPost*) neden ironi sanıldığını, "
                "derin mimarilerin MLP'yi nasıl geçtiğini ve Full FT ile LoRA arasındaki farkları gösterir."
            )
            gr.Dataframe(value=error_df, interactive=False)

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Sarcasm Detection Gradio Demo")
    parser.add_argument("--smoke-test", action="store_true", help="Verify offline inference & export sample figure")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    engine = DemoEngine()
    if args.smoke_test:
        # 1. Valid headline (all 5 models)
        r1 = engine.predict("area man passionate defender of what he imagines constitution to be")
        assert r1["ok"] and len(r1["table"]) == 5
        # 2. Empty input handled gracefully
        r2 = engine.predict("   ")
        assert not r2["ok"] and len(r2["error"]) > 0
        # 3. Oversized >150-word input truncated safely
        r3 = engine.predict("breaking news " * 90)
        assert r3["ok"] and "kırpıldı" in r3["note"]
        # 4. HTML injection escaped
        r4 = engine.predict("<script>alert('xss')</script> shocking report")
        assert r4["ok"] and "<script>" not in r4["heatmap_html"]
        sample_fig = export_demo_attention_sample(engine)
        print(f"Smoke test PASSED. Demo sample figure saved to: {sample_fig}")
        print(r1["table"].to_string(index=False))
        return

    app = build_gradio_app(engine)
    try:
        app.launch(server_name="127.0.0.1", server_port=args.port, inbrowser=False)
    except OSError:
        print(f"Port {args.port} kullanılamıyor (rezerve/meşgul); otomatik boş port seçiliyor...")
        app.launch(server_name="127.0.0.1", server_port=None, inbrowser=False)


if __name__ == "__main__":
    main()
