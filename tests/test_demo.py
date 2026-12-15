import os

from app.demo import (
    _build_demo_sample_figure,
    render_attention_html,
    validate_headline_input,
)


def test_render_attention_html_escapes_html_injection():
    html = render_attention_html(["<script>alert(1)</script>", "great"], [0.8, 0.2], "Attention")
    assert "<script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html


def test_validate_headline_input_rejects_empty_and_accepts_valid():
    ok, msg = validate_headline_input("   \t\n  ")
    assert not ok and len(msg) > 0
    ok2, msg2 = validate_headline_input("Area man finally finishes deep learning project")
    assert ok2 and msg2 == ""


def test_gradio_analytics_disabled_for_offline_demo():
    assert os.environ.get("GRADIO_ANALYTICS_ENABLED") == "False"


def test_demo_sample_figure_threshold_label_does_not_overlap_top_bar():
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.DataFrame(
        [
            {"Model": "RoBERTa Full FT", "İroni Olasılığı (%)": 99.9},
            {"Model": "RoBERTa + LoRA", "İroni Olasılığı (%)": 99.5},
            {"Model": "BiLSTM + Attention", "İroni Olasılığı (%)": 99.8},
            {"Model": "BiLSTM", "İroni Olasılığı (%)": 99.7},
            {"Model": "MLP (TF-IDF)", "İroni Olasılığı (%)": 98.2},
        ]
    )
    fig = _build_demo_sample_figure("test headline", ["test", "headline"], [0.6, 0.4], df)
    try:
        ax_bottom = fig.axes[1]
        top_bar_top = max(p.get_y() + p.get_height() for p in ax_bottom.patches)
        thresh_texts = [t for t in ax_bottom.texts if "Karar Eşiği" in t.get_text()]
        assert len(thresh_texts) == 1
        assert thresh_texts[0].get_position()[1] >= top_bar_top + 0.12
        assert ax_bottom.get_ylim()[1] >= thresh_texts[0].get_position()[1] + 0.35
    finally:
        plt.close(fig)
