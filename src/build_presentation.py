"""Programmatically generate the 10-slide PowerPoint presentation (presentation/sunum.pptx)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from src.config import FIGURES_DIR, METRICS_DIR, PRESENTATION_PATH

# Modern Academic Dark-Navy / Teal / Amber Palette
NAVY = RGBColor(15, 23, 42)       # #0F172A
BLUE = RGBColor(30, 58, 138)      # #1E3A8A
TEAL = RGBColor(14, 165, 233)     # #0EA5E9
EMERALD = RGBColor(13, 148, 136)  # #0D9488
AMBER = RGBColor(217, 119, 6)     # #D97706
BG_LIGHT = RGBColor(248, 250, 252)
CARD_BG = RGBColor(255, 255, 255)
BORDER = RGBColor(203, 213, 225)
TEXT_DARK = RGBColor(15, 23, 42)
TEXT_MUTED = RGBColor(71, 85, 105)
WHITE = RGBColor(255, 255, 255)
ROW_ALT = RGBColor(241, 245, 249)
SOFT_AMBER = RGBColor(254, 243, 199)
SOFT_BLUE = RGBColor(224, 242, 254)

FONT_NAME = "Segoe UI"


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, section_tag: str, title: str, slide_num: int) -> None:
    """Add uniform top header bar and slide footer number."""
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.95), Inches(13.333), Inches(0.06))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    tag_box = slide.shapes.add_textbox(Inches(0.55), Inches(0.10), Inches(8.0), Inches(0.28))
    tf_tag = tag_box.text_frame
    tf_tag.word_wrap = True
    tf_tag.margin_left = tf_tag.margin_top = tf_tag.margin_right = tf_tag.margin_bottom = 0
    p_tag = tf_tag.paragraphs[0]
    p_tag.text = section_tag
    p_tag.font.name = FONT_NAME
    p_tag.font.size = Pt(10.5)
    p_tag.font.bold = True
    p_tag.font.color.rgb = TEAL

    title_box = slide.shapes.add_textbox(Inches(0.55), Inches(0.36), Inches(11.6), Inches(0.52))
    tf_t = title_box.text_frame
    tf_t.word_wrap = True
    tf_t.margin_left = tf_t.margin_top = tf_t.margin_right = tf_t.margin_bottom = 0
    p_t = tf_t.paragraphs[0]
    p_t.text = title
    p_t.font.name = FONT_NAME
    p_t.font.size = Pt(22)
    p_t.font.bold = True
    p_t.font.color.rgb = WHITE

    # Footer
    foot = slide.shapes.add_textbox(Inches(0.55), Inches(7.14), Inches(12.23), Inches(0.28))
    tf_f = foot.text_frame
    tf_f.margin_left = tf_f.margin_top = tf_f.margin_right = tf_f.margin_bottom = 0
    p_f = tf_f.paragraphs[0]
    p_f.text = f"Derin Öğrenme Dönem Projesi — Haber Başlıklarında İroni / Kinaye Tespiti    |    Slayt {slide_num} / 10"
    p_f.alignment = PP_ALIGN.RIGHT
    p_f.font.name = FONT_NAME
    p_f.font.size = Pt(9.5)
    p_f.font.color.rgb = TEXT_MUTED


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: list[str],
    accent_color: RGBColor = BLUE,
    fill_color: RGBColor = CARD_BG,
    body_pt: float = 12.0,
) -> None:
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.adjustments[0] = 0.04
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = BORDER
    shape.line.width = Pt(1.0)

    stripe = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.08), Inches(0.08), Inches(height - 0.16)
    )
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent_color
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.20), Inches(top + 0.12), Inches(width - 0.30), Inches(height - 0.20))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = FONT_NAME
    p0.font.size = Pt(13.5)
    p0.font.bold = True
    p0.font.color.rgb = accent_color
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.name = FONT_NAME
        p.font.size = Pt(body_pt)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(4)


def _style_table(
    table,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    header_bg: RGBColor = NAVY,
    font_pt: float = 10.5,
    highlight_rows: set[int] | None = None,
) -> None:
    for idx, w in enumerate(col_widths):
        table.columns[idx].width = Inches(w)

    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = FONT_NAME
        p.font.size = Pt(font_pt)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT

    hl = highlight_rows or set()
    for r_idx, row in enumerate(rows, start=1):
        bg = SOFT_AMBER if (r_idx - 1) in hl else (ROW_ALT if r_idx % 2 == 0 else WHITE)
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.name = FONT_NAME
            p.font.size = Pt(font_pt)
            p.font.bold = (r_idx - 1) in hl or c_idx == 0
            p.font.color.rgb = TEXT_DARK
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT


def _add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    """Insert image preserving aspect ratio inside bounding box."""
    from PIL import Image

    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    dx = (max_w - w) / 2.0
    dy = (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(left + dx), Inches(top + dy), width=Inches(w), height=Inches(h))


def build_presentation(out_path: Path = PRESENTATION_PATH) -> Path:
    """Create strictly 10 slides aligned with the Deep Learning course syllabus."""
    comp = json.loads((METRICS_DIR / "final_comparison.json").read_text(encoding="utf-8"))
    eda = json.loads((METRICS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    ablation = comp["preprocessing_ablation"]
    ea = json.loads((METRICS_DIR / "error_analysis.json").read_text(encoding="utf-8"))

    by_key = {m["model_key"]: m for m in comp["models"]}
    ft = by_key["roberta_full_ft"]
    lora = by_key["roberta_lora"]
    attn = by_key["bilstm_attention"]
    bilstm = by_key["bilstm"]
    mlp = by_key["mlp"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: Kapak + Ekip Bilgileri ve Görev Dağılımı (Zorunlu Slayt 1)
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    _set_bg(s1, NAVY)

    accent_top = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
    accent_top.fill.solid()
    accent_top.fill.fore_color.rgb = TEAL
    accent_top.line.fill.background()

    badge = s1.shapes.add_textbox(Inches(0.75), Inches(0.55), Inches(11.8), Inches(0.4))
    p_b = badge.text_frame.paragraphs[0]
    p_b.text = "DERİN ÖĞRENME DERSİ  •  DÖNEM PROJESİ SUNUMU  •  14. HAFTA (CANLI DEMO İLE)"
    p_b.font.name = FONT_NAME
    p_b.font.size = Pt(12)
    p_b.font.bold = True
    p_b.font.color.rgb = TEAL

    t1 = s1.shapes.add_textbox(Inches(0.75), Inches(1.05), Inches(11.8), Inches(1.35))
    tf1 = t1.text_frame
    tf1.word_wrap = True
    p_main = tf1.paragraphs[0]
    p_main.text = "Haber Başlıklarında İroni / Kinaye (Sarcasm) Tespiti"
    p_main.font.name = FONT_NAME
    p_main.font.size = Pt(34)
    p_main.font.bold = True
    p_main.font.color.rgb = WHITE

    p_sub = tf1.add_paragraph()
    p_sub.text = (
        "Sıfırdan BiLSTM + Additive Self-Attention ile RoBERTa Full Fine-Tuning ve LoRA (PEFT) Karşılaştırması"
    )
    p_sub.font.name = FONT_NAME
    p_sub.font.size = Pt(16)
    p_sub.font.color.rgb = RGBColor(203, 213, 225)
    p_sub.space_before = Pt(8)

    # Highlight KPI pills on cover
    kpis = [
        ("28.503 Başlık", "Sızıntısız & Tekilleştirilmiş"),
        ("5 Derin Model", "MLP → BiLSTM+Attn → LoRA/FT"),
        (f"%{ft['macro_f1']*100:.2f} Makro-F1", "RoBERTa Full FT Test Zirvesi"),
        (f"%{lora['trainable_pct']:.2f} Parametre", f"LoRA ({lora['disk_size_mb']:.1f} MB) → %{lora['macro_f1']*100:.2f} F1"),
    ]
    for i, (val, desc) in enumerate(kpis):
        x = 0.75 + i * 3.0
        box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.65), Inches(2.82), Inches(1.05))
        box.adjustments[0] = 0.08
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor(30, 41, 59)
        box.line.color.rgb = TEAL if i % 2 == 0 else AMBER
        box.line.width = Pt(1.2)
        tf_k = box.text_frame
        tf_k.word_wrap = True
        pk1 = tf_k.paragraphs[0]
        pk1.text = val
        pk1.alignment = PP_ALIGN.CENTER
        pk1.font.name = FONT_NAME
        pk1.font.size = Pt(18)
        pk1.font.bold = True
        pk1.font.color.rgb = WHITE
        pk2 = tf_k.add_paragraph()
        pk2.text = desc
        pk2.alignment = PP_ALIGN.CENTER
        pk2.font.name = FONT_NAME
        pk2.font.size = Pt(10.5)
        pk2.font.color.rgb = RGBColor(203, 213, 225)

    # Mandatory 3-person team & role distribution table on Slide 1
    lbl_team = s1.shapes.add_textbox(Inches(0.75), Inches(3.98), Inches(11.8), Inches(0.35))
    ptl = lbl_team.text_frame.paragraphs[0]
    ptl.text = "Grup Üyeleri ve Görev Dağılımı (3 Kişilik Ekip)"
    ptl.font.name = FONT_NAME
    ptl.font.size = Pt(14)
    ptl.font.bold = True
    ptl.font.color.rgb = TEAL

    tbl_shape1 = s1.shapes.add_table(4, 4, Inches(0.75), Inches(4.38), Inches(11.83), Inches(2.45))
    _style_table(
        tbl_shape1.table,
        headers=["Ekip", "Ad - Soyad", "Öğrenci No", "Proje Görev Dağılımı"],
        rows=[
            ["Üye 1", "[Ad Soyad 1]", "[Öğrenci No 1]", "Veri analizi (EDA), temizleme, veri sızıntısı önlemi, veri bölme, MLP (+ ablasyon) ve BiLSTM deneyleri"],
            ["Üye 2", "[Ad Soyad 2]", "[Öğrenci No 2]", "Sıfırdan PyTorch BiLSTM+Attention mimarisi, RoBERTa Full FT & LoRA (peft) eğitimi, hata analizi"],
            ["Üye 3", "[Ad Soyad 3]", "[Öğrenci No 3]", "Çevrimdışı Gradio canlı demo, Attention ısı haritası, GitHub dokümantasyonu, teknik rapor ve sunum"],
        ],
        col_widths=[1.05, 2.05, 1.85, 6.88],
        header_bg=BLUE,
        font_pt=11.0,
    )

    # =========================================================================
    # SLIDE 2: 1. Problem Tanımı — Veri Seti, Sızıntı Önlemi & Ön İşleme
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    _set_bg(s2, BG_LIGHT)
    _add_header(s2, "1. Problem Tanımı", "Problem, Veri Seti Özellikleri ve İki Katmanlı Ön İşleme", 2)

    _add_card(
        s2, 0.55, 1.22, 5.75, 2.35,
        "Problem ve Veri Seti (News Headlines v2)",
        [
            "Amaç: İngilizce haber başlıklarını İronik (TheOnion) / Ciddi (HuffPost) olarak ikili sınıflandırma.",
            f"Ham veri: {eda['cleaning']['raw_rows']:,} başlık → 116 kopya temizlendi → {eda['cleaning']['clean_rows']:,} özgün başlık.",
            "Veri sızıntısı önlemi: Kaynak alan adını sızdıran article_link tamamen çıkarıldı; sıfır bölme çakışması doğrulandı.",
            "Katmanlı bölme (seed=42): 19.952 Eğitim (%70) / 4.275 Doğrulama (%15) / 4.276 Test (%15).",
        ],
        accent_color=BLUE,
        body_pt=11.2,
    )

    _add_card(
        s2, 0.55, 3.74, 5.75, 3.22,
        "İki Katmanlı Ön İşleme & Ablasyon Kanıtı",
        [
            "Geleneksel & Sıfırdan Modeller: Küçük harf, sayılar → <num>, noktalama silinmeden ayrıldı; stopword'ler korundu.",
            "Transformer (RoBERTa): Ön-eğitim dağılımını korumak için yalnızca minimal boşluk temizliği (max_length=64, >%99,9 kapsam).",
            f"Ön İşleme Ablasyonu (MLP): Klasik agresif temizlik (stopword+noktalama silme) Test F1 = %{ablation['aggressive_cleaning']['test_macro_f1']*100:.2f}.",
            f"İroni-Duyarlı Temizlik Test F1 = %{ablation['sarcasm_aware_cleaning']['test_macro_f1']*100:.2f} → Tek başına +{ablation['f1_gain_sarcasm_aware']*100:.2f} puan F1 artışı!",
        ],
        accent_color=AMBER,
        fill_color=SOFT_AMBER,
        body_pt=11.2,
    )

    _add_picture_fit(s2, FIGURES_DIR / "eda_class_and_length.png", 6.45, 1.25, 6.40, 5.65)

    # =========================================================================
    # SLIDE 3: 2. Yapılan Çalışmalar — Klasik ve Ardışık Yaklaşımlar
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    _set_bg(s3, BG_LIGHT)
    _add_header(s3, "2. Yapılan Çalışmalar (Literatür Taraması)", "Klasik NLP ve Ardışık Derin Öğrenme Yaklaşımları", 3)

    _add_card(
        s3, 0.55, 1.25, 3.92, 5.65,
        "TF-IDF + Klasik Modeller / MLP",
        [
            "Yaklaşım: Unigram/bigram frekans vektörleri üzerinde Lojistik Regresyon, SVM veya çok katmanlı algılayıcı (MLP).",
            "Güçlü Yönler: Çok hızlı eğitim (<15 sn), düşük bellek, belirgin kalıpları ('area man', 'clearly') kolayca yakalar.",
            "Zayıf Yönler: Kelime sırasını ve cümle içi bağlamsal zıtlığı modelleyemez; eşanlamlı ve ince hicivde başarısız olur.",
            "Örnek Tuzak: 'tearless onions' ifadesindeki 'onions' kelimesine takılıp gerçek haberi %96 ironi sanabilir.",
        ],
        accent_color=RGBColor(100, 116, 139),
        body_pt=11.5,
    )

    _add_card(
        s3, 4.70, 1.25, 3.92, 5.65,
        "1D-CNN ve Hibrit CNN-LSTM",
        [
            "Literatür: Ghosh & Veale (2016), sosyal medya ironisinde CNN + LSTM + DNN birleşiminin tekil ağları geçtiğini göstermiştir.",
            "Güçlü Yönler: 1D-CNN yerel n-gram özniteliklerini (3–5 kelime penceresi) yüksek hızda çıkarır.",
            "Zayıf Yönler: Sabit filtre penceresi nedeniyle başlığın başı ile sonu arasındaki uzun erimli anlam zıtlığını kaçırır.",
            "Sınırlılık: Hangi kelimenin ironi kararını tetiklediğini doğrudan yorumlamak zordur.",
        ],
        accent_color=TEAL,
        body_pt=11.5,
    )

    _add_card(
        s3, 8.85, 1.25, 3.92, 5.65,
        "RNN / BiLSTM / BiGRU Mimarileri",
        [
            "Literatür: Misra & Arora (2023), News Headlines veri setinde çift yönlü yinelemeli ağların bağlamı koruyarak ~%86–89 bandına çıktığını raporlamıştır.",
            "Güçlü Yönler: Çift yönlü akış sayesinde her kelimeyi hem sol hem sağ bağlamıyla kodlar; kelime sırasını doğrudan öğrenir.",
            "Zayıf Yönler: Yalnızca eğitim verisindeki sözlüğe bağlıdır; önceden eğitilmiş dünya bilgisi eksiktir.",
            "Çözüm İhtiyacı: Tüm kelimelere eşit ağırlık vermek yerine kritik kelimelere odaklanan Attention katmanı gerekir.",
        ],
        accent_color=BLUE,
        body_pt=11.5,
    )

    # =========================================================================
    # SLIDE 4: 2. Yapılan Çalışmalar — Attention, Transformer ve LoRA
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    _set_bg(s4, BG_LIGHT)
    _add_header(s4, "2. Yapılan Çalışmalar (Literatür Taraması)", "Attention, Transformer ve LoRA: Karşılaştırmalı Analiz", 4)

    tbl_lit = s4.shapes.add_table(5, 4, Inches(0.55), Inches(1.25), Inches(12.23), Inches(3.25))
    _style_table(
        tbl_lit.table,
        headers=["Yaklaşım / Çalışma", "Temel Mekanizma", "Güçlü Yönleri", "Zayıf Yönleri"],
        rows=[
            [
                "Additive Attention\n(Bahdanau vd., 2015)",
                "BiLSTM gizli durumları üzerinde öğrenilen α_t ağırlıklı bağlam vektörü",
                "Sıfırdan hafif mimari; doğrudan kelime bazlı açıklanabilir ısı haritası",
                "Ön-eğitimli dünya bilgisi olmadan ince kültürel ironide sınırlı kalır",
            ],
            [
                "Transformer / BERT\n(Vaswani 2017; Devlin 2019)",
                "Çok başlı öz-dikkat (Multi-Head Self-Attention) + büyük derlem ön-eğitimi",
                "Uzun erimli bağlam zıtlığını ve geniş dünya bilgisini yüksek F1 ile çözer",
                "Tam ince ayar (Full FT) yüksek VRAM, uzun eğitim ve ~500 MB ağırlık ister",
            ],
            [
                "RoBERTa\n(Liu vd., 2019)",
                "Dinamik maskeleme + Byte-Level BPE ile optimize edilmiş BERT mimarisi",
                "Kısa haber başlıklarında güçlü temsil; noktalama ve büyük/küçük harfi korur",
                "125M parametrenin tamamını güncellemek küçük veri setlerinde aşırı öğrenmeye açık",
            ],
            [
                "LoRA (PEFT)\n(Hu vd., 2022)",
                "Dondurulmuş W₀ ağırlıklarına düşük ranklı ΔW = (α/r)BA adaptörü",
                "<%1 eğitilebilir parametre, 70× küçük disk, düşük overfitting riski",
                "Rank (r) ve hedef katman seçimine duyarlı; Full FT'nin 1–2 puan gerisinde kalabilir",
            ],
        ],
        col_widths=[2.55, 3.15, 3.30, 3.23],
        header_bg=NAVY,
        font_pt=10.2,
    )

    _add_card(
        s4, 0.55, 4.72, 12.23, 2.22,
        "Çalışmamızın Bilimsel Konumu ve Seçim Gerekçesi",
        [
            "Literatürdeki çalışmalar genellikle ya yalnızca sıfırdan RNN/CNN'lere ya da yalnızca ağır Full Fine-Tuning Transformer'lara odaklanır.",
            "Bu projede aynı sızıntısız veri bölmesi üzerinde 5 mimariyi (MLP → BiLSTM → Sıfırdan BiLSTM+Attention → RoBERTa Full FT → RoBERTa+LoRA) kontrollü biçimde yarıştırıyoruz.",
            "Böylece hem kendi yazdığımız PyTorch Attention katmanının açıklanabilirliğini hem de LoRA'nın doğruluk / parametre / VRAM / disk ödünleşimini tek deneyde kanıtlıyoruz.",
        ],
        accent_color=EMERALD,
        fill_color=SOFT_BLUE,
        body_pt=11.5,
    )

    # =========================================================================
    # SLIDE 5: 3. Kendi Çözümümüz — Mimari Yapı
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    _set_bg(s5, BG_LIGHT)
    _add_header(s5, "3. Kendi Çözümümüz", "Özel BiLSTM + Additive Attention ve RoBERTa Full FT / LoRA Mimarisi", 5)

    # Left panel: Custom BiLSTM + Attention pipeline blocks
    _add_card(s5, 0.55, 1.22, 5.95, 5.72, "A. Sıfırdan PyTorch Mimari: BiLSTM + Additive Self-Attention", [], accent_color=EMERALD)
    left_blocks = [
        ("1. Girdi & Sözlük", "İroni-duyarlı tokenler (min_freq=2, V=12.197, max_len=64)", NAVY),
        ("2. Embedding + Dropout", "128 boyutlu öğrenilen kelime gömme + Dropout(0.3)", BLUE),
        ("3. 2 Katmanlı BiLSTM", "hidden=128/yön → 256 boyutlu çift yönlü bağlam (h_t)", TEAL),
        ("4. Özel Additive Attention", "u_t = tanh(W·h_t + b),  α_t = softmax_mask(vᵀu_t),  c = Σ α_t h_t", AMBER),
        ("5. Sınıflandırıcı & Açıklama", "Linear(256→128)→ReLU→Linear(1) + Kelime Isı Haritası (α_t)", EMERALD),
    ]
    for idx, (b_title, b_desc, b_col) in enumerate(left_blocks):
        y = 1.72 + idx * 1.00
        sh = s5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.85), Inches(y), Inches(5.35), Inches(0.76))
        sh.adjustments[0] = 0.12
        sh.fill.solid()
        sh.fill.fore_color.rgb = b_col
        sh.line.fill.background()
        tf = sh.text_frame
        tf.word_wrap = True
        p1 = tf.paragraphs[0]
        p1.text = b_title
        p1.font.name = FONT_NAME
        p1.font.size = Pt(11.5)
        p1.font.bold = True
        p1.font.color.rgb = WHITE
        p2 = tf.add_paragraph()
        p2.text = b_desc
        p2.font.name = FONT_NAME
        p2.font.size = Pt(9.8)
        p2.font.color.rgb = RGBColor(241, 245, 249)
        if idx < len(left_blocks) - 1:
            arr = s5.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(3.40), Inches(y + 0.78), Inches(0.24), Inches(0.20))
            arr.fill.solid()
            arr.fill.fore_color.rgb = TEXT_MUTED
            arr.line.fill.background()

    # Right panel: RoBERTa Full FT vs LoRA
    _add_card(
        s5, 6.80, 1.22, 5.98, 2.75,
        "B. RoBERTa-base Full Fine-Tuning (Referans Üst Sınır)",
        [
            "Omurga: 12 katmanlı Transformer Encoder, 12 dikkat başı, hidden=768, Byte-Level BPE tokenizer.",
            f"Tüm ağırlıklar güncellenir: {ft['trainable_params']:,} eğitilebilir parametre (%100).",
            "Kayıt boyutu: 478,91 MB tam model ağırlığı; son katman [CLS] dikkat haritası çıkarımı desteklenir.",
        ],
        accent_color=BLUE,
        body_pt=11.2,
    )

    _add_card(
        s5, 6.80, 4.18, 5.98, 2.76,
        "C. RoBERTa-base + LoRA (PEFT — Düşük Ranklı Adaptör)",
        [
            "Matematiksel Formül: W = W₀ + (α / r) · B · A  (W₀ dondurulur, yalnızca A ve B eğitilir).",
            "Konfigürasyon: r = 8, lora_alpha = 16, lora_dropout = 0.1, hedef katmanlar = [query, value].",
            f"Yalnızca {lora['trainable_params']:,} parametre (%0,71 — 140× azalma) eğitilir; adaptör boyutu yalnızca {lora['disk_size_mb']:.2f} MB (70,5× küçük).",
        ],
        accent_color=AMBER,
        fill_color=SOFT_AMBER,
        body_pt=11.2,
    )

    # =========================================================================
    # SLIDE 6: 3. Kendi Çözümümüz — Eğitim Süreci ve Hiperparametreler
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    _set_bg(s6, BG_LIGHT)
    _add_header(s6, "3. Kendi Çözümümüz", "Eğitim Süreci, Hiperparametreler ve Donanım Kurgusu", 6)

    tbl_hp = s6.shapes.add_table(6, 7, Inches(0.55), Inches(1.25), Inches(12.23), Inches(3.35))
    _style_table(
        tbl_hp.table,
        headers=["Model", "Temsil", "Mimari / Rank", "Kayıp", "Optimizer & LR", "Batch / Max Epoch", "Erken Durdurma"],
        rows=[
            ["MLP (TF-IDF)", "1–2 n-gram (15K)", "256→64→1, Drop 0.3", "BCEWithLogits", "AdamW, 1e-3", "128 / 15", "Val F1 (p=3)"],
            ["BiLSTM", "Sözlük (12.197)", "2L BiLSTM (128/yön)", "BCEWithLogits", "AdamW, 1e-3", "128 / 15", "Val F1 (p=3)"],
            ["BiLSTM + Attention", "Sözlük (12.197)", "BiLSTM + Additive Attn", "BCEWithLogits", "AdamW, 1e-3", "128 / 15", "Val F1 (p=3)"],
            ["RoBERTa + LoRA", "Byte-BPE (L=64)", "r=8, α=16 (Q, V)", "CrossEntropy", "AdamW, 2e-4 + Warmup", "32 / 5 (FP16)", "Val F1 (p=2)"],
            ["RoBERTa Full FT", "Byte-BPE (L=64)", "12L Encoder (%100)", "CrossEntropy", "AdamW, 2e-5 + Warmup", "32 / 4 (FP16)", "Val F1 (p=2)"],
        ],
        col_widths=[1.85, 1.75, 2.05, 1.45, 2.15, 1.55, 1.43],
        header_bg=NAVY,
        font_pt=10.0,
        highlight_rows={2, 3},
    )

    _add_card(
        s6, 0.55, 4.82, 5.95, 2.12,
        "Donanım ve Bellek Optimizasyonu (RTX 3060 6 GB)",
        [
            "GPU: NVIDIA GeForce RTX 3060 Laptop (6 GB VRAM), PyTorch 2.6.0+cu124.",
            "Transformer eğitimlerinde karma duyarlılık (FP16 AMP) ve gradyan kırpma (max_norm=1.0) ile VRAM ~2,3–2,5 GB bandında tutuldu.",
            "Tüm eğitimlerde çevrimdışı yerel ağırlık önbelleği (use_kernels=False) kullanıldı.",
        ],
        accent_color=BLUE,
        body_pt=10.8,
    )

    _add_card(
        s6, 6.80, 4.82, 5.98, 2.12,
        "Adil Deney ve Tekrar Üretilebilirlik Protokolü",
        [
            "Sabit tohum (seed=42) Python, NumPy ve PyTorch/CUDA katmanlarında uygulandı.",
            "Tüm 5 model birebir aynı train.csv / val.csv / test.csv bölmelerini kullandı.",
            "En iyi ağırlık seçimi yalnızca Doğrulama Makro-F1 skoruna göre yapıldı; saklı test seti (N=4.276) yalnızca final değerlendirmede açıldı.",
        ],
        accent_color=EMERALD,
        body_pt=10.8,
    )

    # =========================================================================
    # SLIDE 7: 4. Elde Edilen Sonuçlar — 5 Model & LoRA Verimlilik
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    _set_bg(s7, BG_LIGHT)
    _add_header(s7, "4. Elde Edilen Sonuçlar", "Test Seti Performansı (N = 4.276) ve LoRA Verimlilik Analizi", 7)

    tbl_res = s7.shapes.add_table(6, 8, Inches(0.55), Inches(1.14), Inches(12.23), Inches(2.22))
    _style_table(
        tbl_res.table,
        headers=["Model", "Doğruluk", "Makro-F1", "ROC-AUC", "Eğitilebilir Param.", "Süre (sn)", "VRAM (MB)", "Disk (MB)"],
        rows=[
            [
                r["model_name"],
                f"%{r['accuracy']*100:.2f}",
                f"%{r['macro_f1']*100:.2f}",
                f"%{r['roc_auc']*100:.2f}",
                f"{r['trainable_params']:,} (%{r['trainable_pct']:.2f})",
                f"{r['train_time_sec']:.1f}",
                f"{r['peak_vram_mb']:.0f}",
                f"{r['disk_size_mb']:.2f}",
            ]
            for r in comp["models"]
        ],
        col_widths=[2.10, 1.12, 1.15, 1.12, 2.70, 1.25, 1.40, 1.39],
        header_bg=NAVY,
        font_pt=9.8,
        highlight_rows={3, 4},
    )

    _add_picture_fit(s7, FIGURES_DIR / "lora_efficiency.png", 0.55, 3.46, 12.23, 3.58)

    # =========================================================================
    # SLIDE 8: 4. Elde Edilen Sonuçlar — Karmaşıklık Matrisleri & Hata Analizi
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    _set_bg(s8, BG_LIGHT)
    _add_header(s8, "4. Elde Edilen Sonuçlar", "Karmaşıklık Matrisleri ve Kategorize Edilmiş Hata Analizi", 8)

    _add_picture_fit(s8, FIGURES_DIR / "confusion_matrices.png", 0.45, 1.15, 6.25, 5.85)

    _add_card(
        s8, 6.82, 1.18, 5.96, 1.40,
        f"1. Yanlış Pozitifler (Full FT: {ea['summary_counts']['ref_false_positives']} | LoRA: 80 — Daha Düşük!)",
        [
            "Absürt ama gerçek HuffPost haberleri hicivle karışıyor:",
            "\"microsoft unveils next best thing to teleportation\" (Tüm modeller >%96 İronik).",
        ],
        accent_color=AMBER,
        body_pt=10.5,
    )

    _add_card(
        s8, 6.82, 2.68, 5.96, 1.40,
        f"2. Yanlış Negatifler (Full FT: {ea['summary_counts']['ref_false_negatives']} vaka)",
        [
            "Çok kısa (\"it's shark week!\") veya dünya bilgisi isteyen ince taşlamalar:",
            "\"gary cohn resigns in protest of trump's bigoted comments towards aluminum\"",
        ],
        accent_color=BLUE,
        body_pt=10.5,
    )

    _add_card(
        s8, 6.82, 4.18, 5.96, 1.35,
        f"3. MLP Yanıldı → Derin Modeller Doğru Bildi ({ea['summary_counts']['mlp_wrong_deep_right_count']} vaka)",
        [
            "\"we tested the new 'tearless' onions to see if they really work\" (Gerçek):",
            "MLP 'onions' kelimesine aldanıp %96,0 İronik derken RoBERTa %0,05 ile bildi.",
        ],
        accent_color=EMERALD,
        body_pt=10.5,
    )

    _add_card(
        s8, 6.82, 5.63, 5.96, 1.35,
        f"4. Full FT vs LoRA Anlaşmazlığı ({ea['summary_counts']['full_ft_vs_lora_disagreement_count']} vaka)",
        [
            "\"pope francis thinks you spend too much time on facebook\" (Gerçek):",
            "Full FT %99,96 ile yanılırken LoRA (%2,46) doğru bildi (daha iyi kalibrasyon).",
        ],
        accent_color=TEAL,
        body_pt=10.5,
    )

    # =========================================================================
    # SLIDE 9: 5. Demo / Uygulama — Gradio Arayüzü ve Attention Isı Haritası
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    _set_bg(s9, BG_LIGHT)
    _add_header(s9, "5. Demo / Uygulama", "Çevrimdışı Gradio Canlı Arayüzü ve Attention Isı Haritası", 9)

    _add_picture_fit(s9, FIGURES_DIR / "demo_attention_sample.png", 0.48, 1.22, 8.15, 5.75)

    _add_card(
        s9, 8.78, 1.22, 4.00, 3.05,
        "3 Sekmeli Canlı Demo Mimarisi",
        [
            "Sekme 1: Canlı Tahmin & 5 Model Yan Yana Karşılaştırma + Kelime Dikkat Haritası.",
            "Sekme 2: Saklı Test Metrik Tablosu & LoRA Verimlilik Grafikleri.",
            "Sekme 3: İnteraktif Hata Analizi Vitrini (FP/FN & Anlaşmazlıklar).",
            "Tek tıkla hazır zorlu örnekler veya sınıftan anlık cümle girişi.",
        ],
        accent_color=BLUE,
        body_pt=10.8,
    )

    _add_card(
        s9, 8.78, 4.42, 4.00, 2.52,
        "Güvenilirlik ve Çevrimdışı Çalışma",
        [
            "Tamamen yerel checkpoints/ üzerinden çalışır (local_files_only=True) — sunumda internet gerekmez.",
            "Boş girdi koruması, >64 token otomatik kırpma ve HTML enjeksiyon kaçışı (testlerle doğrulandı).",
            "RTX 3060 üzerinde anlık çıkarım (~15–180 ms).",
        ],
        accent_color=EMERALD,
        fill_color=SOFT_BLUE,
        body_pt=10.8,
    )

    # =========================================================================
    # SLIDE 10: 5. Demo / Uygulama — Canlı Gösterim, GitHub Özeti & Kapanış
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    _set_bg(s10, BG_LIGHT)
    _add_header(s10, "5. Demo / Uygulama", "Canlı Demo Senaryoları, Tekrar Üretilebilir Depo ve Sonuç", 10)

    _add_card(
        s10, 0.55, 1.22, 6.05, 3.65,
        "Canlı Demo Çalıştırma ve Test Senaryoları",
        [
            "Başlatma komutu:  .venv\\Scripts\\python.exe -m app.demo  →  http://127.0.0.1:7860",
            "Senaryo 1 (Bariz İroni): \"nation's dogs vow to keep barking at nothing until demands are met\"",
            "Senaryo 2 (MLP Tuzak Testi): \"we tested the new 'tearless' onions to see if they really work\"",
            "Senaryo 3 (Full FT vs LoRA): \"pope francis thinks you spend too much time on facebook\"",
            "Senaryo 4 (Jüri / Sınıf Testi): Sunum anında verilen özgün İngilizce başlıkların canlı analizi.",
        ],
        accent_color=BLUE,
        body_pt=11.0,
    )

    _add_card(
        s10, 6.82, 1.22, 5.96, 3.65,
        "Özet Bulgular & GitHub Dokümantasyonu",
        [
            "İroni-duyarlı ön işleme tek başına +6,97 puan Makro-F1 kazandırdı (%79,39 → %86,37).",
            f"RoBERTa Full FT %{ft['macro_f1']*100:.2f} F1 ile en yüksek doğruluğa, RoBERTa + LoRA ise yalnızca %0,71 parametre ve 6,79 MB ile %{lora['macro_f1']*100:.2f} F1 + daha düşük FP'ye (80 vs 106) ulaştı.",
            f"Özel BiLSTM + Attention, {attn['latency_ms_per_sample']:.3f} ms/örnek uçtan uca gecikme ve doğrudan kelime dikkat haritası sundu.",
            "GitHub'a hazır depo: Modüler src/, otomatik pytest test paketi, docs/teknik_rapor.md, README.md ve 6,79 MB LoRA adaptörü.",
        ],
        accent_color=EMERALD,
        body_pt=11.0,
    )

    closing = s10.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(5.12), Inches(12.23), Inches(1.82))
    closing.adjustments[0] = 0.08
    closing.fill.solid()
    closing.fill.fore_color.rgb = NAVY
    closing.line.color.rgb = TEAL
    closing.line.width = Pt(1.5)
    tf_c = closing.text_frame
    tf_c.word_wrap = True
    pc1 = tf_c.paragraphs[0]
    pc1.text = "CANLI DEMO GÖSTERİMİ  &  SORU - CEVAP"
    pc1.alignment = PP_ALIGN.CENTER
    pc1.font.name = FONT_NAME
    pc1.font.size = Pt(24)
    pc1.font.bold = True
    pc1.font.color.rgb = WHITE
    pc1.space_before = Pt(16)

    pc2 = tf_c.add_paragraph()
    pc2.text = "Dinlediğiniz için teşekkürler! Şimdi Gradio arayüzünde canlı testlere geçebiliriz."
    pc2.alignment = PP_ALIGN.CENTER
    pc2.font.name = FONT_NAME
    pc2.font.size = Pt(14)
    pc2.font.color.rgb = TEAL
    pc2.space_before = Pt(8)

    # Embed concise Turkish speaker notes into PowerPoint Presenter View for all 10 slides
    speaker_notes = [
        (
            "[Üye 1 — ~45 sn]\n"
            "Merhaba hocam, merhaba arkadaşlar. Bugün 'Haber Başlıklarında İroni / Kinaye Tespiti' projemizi sunacağız. "
            "Ders kapsamındaki 5 farklı derin öğrenme mimarisini (MLP, BiLSTM, sıfırdan BiLSTM+Attention, RoBERTa Full FT ve RoBERTa+LoRA) "
            "aynı sızıntısız veri bölmesi üzerinde karşılaştırdık. 3 kişilik ekibimizin görev dağılımını ekranda görebilirsiniz: "
            "Üye 1 veri/temel modeller, Üye 2 özel Attention/RoBERTa/LoRA ve hata analizi, Üye 3 canlı demo/rapor/sunum."
        ),
        (
            "[Üye 1 — ~1 dk 15 sn]\n"
            "Veri setimiz News Headlines v2 (28.619 ham başlık: TheOnion ironik, HuffPost ciddi). "
            "Veri sızıntısını önlemek için alan adını belli eden article_link sütununu tamamen çıkardık ve bölme öncesi 116 kopya başlığı temizledik (28.503 özgün başlık, %70/%15/%15 stratified split, seed=42). "
            "İki katmanlı ön işleme kurduk: MLP/BiLSTM'de sayılar <num>, noktalama ayrık ve stopword'ler korundu; RoBERTa'ya minimal ham metin verildi. "
            "Ön işleme ablasyonu kanıtladı: stopword ve noktalamayı silmek MLP F1'ini %79,39'a düşürürken korumak %86,37'ye çıkarıyor (+6,97 puan!)."
        ),
        (
            "[Üye 1 — ~55 sn]\n"
            "Literatürde ilk dalga TF-IDF + klasik modeller/MLP: hızlı ama kelime sırasını ve bağlam zıtlığını kaçırıyor ('tearless onions' tuzağı). "
            "İkinci dalga 1D-CNN ve CNN-LSTM (Ghosh & Veale, 2016): yerel n-gramları yakalıyor ama sabit pencere uzun erimli zıtlıkta zayıf. "
            "Üçüncü dalga BiLSTM/BiGRU (Misra & Arora, 2023): çift yönlü bağlamla ~%86-89 bandına çıkıyor ama kritik kelimeleri öne çıkaracak Attention katmanına ihtiyaç var. Sözü Üye 2'ye bırakıyorum."
        ),
        (
            "[Üye 2 — ~55 sn]\n"
            "Attention (Bahdanau 2015) her kelimeye öğrenilen ağırlık vererek açıklanabilirlik sağlar. "
            "Transformer ve RoBERTa (Vaswani 2017; Liu 2019) ön-eğitimli dünya bilgisiyle %90+ F1'e ulaşır ama 125M parametreyi eğitmek maliyetli ve overfitting'e açık. "
            "LoRA (Hu 2022) temel ağırlıkları dondurup düşük ranklı adaptörlerle <%1 parametre eğitir. "
            "Çalışmamız aynı veri üzerinde sıfırdan BiLSTM+Attention ile RoBERTa Full FT ve LoRA'yı birlikte kıyaslayarak literatürdeki boşluğu kapatır."
        ),
        (
            "[Üye 2 — ~1 dk]\n"
            "Solda sıfırdan PyTorch ile yazdığımız BiLSTM + Additive Self-Attention akışı var: 12.197 kelimelik sözlük → Embedding(128) → 2 katmanlı BiLSTM(128/yön) → maskeli Additive Attention (u_t = tanh(Wh_t+b), α_t) → sınıflandırıcı + kelime ısı haritası. "
            "Sağda RoBERTa-base üzerinde Full FT (124,6M parametre %100, 478,9 MB) ile LoRA (r=8, alpha=16, query/value; yalnızca 887K parametre %0,71, 6,79 MB — 140× az parametre, 70,5× küçük disk) karşılaştırması yer alıyor."
        ),
        (
            "[Üye 2 — ~45 sn]\n"
            "Tüm 5 model NVIDIA RTX 3060 (6 GB VRAM) üzerinde aynı bölmeler ve seed=42 ile eğitildi. "
            "Sıfırdan modellerde BCEWithLogitsLoss, AdamW (lr=1e-3), batch 128 ve val F1 erken durdurma kullandık. "
            "Transformer'larda FP16 AMP, max_length=64, batch 32, %10 warmup uyguladık (Full FT lr=2e-5, LoRA lr=2e-4). "
            "4.276 başlıklık saklı test seti yalnızca final değerlendirmede açıldı."
        ),
        (
            "[Üye 2 — ~1 dk 10 sn]\n"
            "Saklı test seti (N=4.276): MLP %86,37, BiLSTM %86,61, özel BiLSTM+Attention %86,42 (sıfırdan en yüksek ROC-AUC %94,16 ve en düşük gecikme 0,041 ms). "
            "RoBERTa Full FT %93,49 Makro-F1 ve %98,45 ROC-AUC ile zirvede. "
            "En çarpıcı bulgu: RoBERTa+LoRA 140× daha az parametre (%0,71) ve 70,5× daha küçük diskle (6,79 MB vs 478,9 MB) %91,57 F1 ve %98,01 ROC-AUC elde ediyor."
        ),
        (
            "[Üye 2 — ~1 dk]\n"
            "Karmaşıklık matrislerinde LoRA yalnızca 80 Yanlış Pozitif üretirken Full FT 106 FP üretiyor (daha iyi kalibrasyon). "
            "Hata analizinde 4 grup öne çıkıyor: (1) Absürt gerçek HuffPost haberleri ('microsoft unveils next best thing to teleportation'), "
            "(2) Aşırı kısa ('it's shark week!') veya dünya bilgisi isteyen FN'ler ('comments towards aluminum'), "
            "(3) MLP'nin yanılıp derin modellerin bildiği 210 vaka ('tearless onions'), "
            "(4) Full FT vs LoRA anlaşmazlığı (260 vaka; 'pope francis... facebook' haberini LoRA doğru bildi). Sözü canlı demo için Üye 3'e bırakıyorum."
        ),
        (
            "[Üye 3 — ~55 sn]\n"
            "Modellerimizi tamamen çevrimdışı çalışan 3 sekmeli Gradio uygulamasına entegre ettik (local_files_only=True, sıfır internet bağımlılığı). "
            "Soldaki örnekte 'nation's dogs vow to keep barking at nothing until demands are met' başlığında BiLSTM+Attention'ın 'nation' (%14,9) ve 'keep' (%11,2) kelimelerine odaklandığını ve 5 modelin tamamının yan yana tahminlerini görüyoruz. "
            "Arayüz boş girdi koruması, >64 token kırpma ve HTML kaçışı ile test edilerek güvenceye alındı."
        ),
        (
            "[Üye 3 — ~2 dk (Canlı Demo dâhil)]\n"
            "Özet: İroni-duyarlı ön işleme +6,97 F1; RoBERTa Full FT %93,49 F1; LoRA %0,71 parametre ve 6,79 MB ile %91,57 F1 + daha düşük FP (80 vs 106); GitHub'a hazır 21 testli repo. "
            "Şimdi http://127.0.0.1:7860 adresinde canlı demoya geçelim: 1) 'nation's dogs...' ile Attention haritası, 2) 'tearless onions' ile MLP tuzağı, 3) 'pope francis...' ile LoRA farkı, 4) Hocamızdan/sınıftan canlı bir İngilizce cümle alıp test edelim. Teşekkürler!"
        ),
    ]
    for slide, note_text in zip(prs.slides, speaker_notes):
        slide.notes_slide.notes_text_frame.text = note_text

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    return out_path


if __name__ == "__main__":
    saved = build_presentation()
    print(f"Presentation saved successfully to: {saved}")
