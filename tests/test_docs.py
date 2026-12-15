import json
from pathlib import Path


def test_report_and_readme_complete_and_consistent():
    report_path = Path("docs/teknik_rapor.md")
    readme_path = Path("README.md")
    assert report_path.exists()
    assert readme_path.exists()

    report = report_path.read_text(encoding="utf-8")
    readme = readme_path.read_text(encoding="utf-8")
    comp = json.loads(Path("results/metrics/final_comparison.json").read_text(encoding="utf-8"))

    for doc in (report, readme):
        assert "TBD" not in doc and "TODO" not in doc and "XX%" not in doc
        assert "LoRA" in doc and "BiLSTM" in doc and "RoBERTa" in doc
        assert "Mehmet Emin Durmuş" in doc and "Selim Öztürk" in doc and "Mehmet Efe Kayacık" in doc

    for row in comp["models"]:
        f1_pct = f"{row['macro_f1'] * 100:.2f}"
        assert f1_pct in report, f"Missing {row['model_name']} Macro-F1 ({f1_pct}) in teknik_rapor.md"
        assert f1_pct in readme, f"Missing {row['model_name']} Macro-F1 ({f1_pct}) in README.md"


def test_word_report_docx_complete_with_tables_and_figures():
    from docx import Document

    docx_path = Path("docs/teknik_rapor.docx")
    assert docx_path.exists()
    doc = Document(str(docx_path))

    assert len(doc.tables) == 3, f"Expected 3 styled tables, got {len(doc.tables)}"
    assert len(doc.inline_shapes) == 6, f"Expected 6 embedded figures, got {len(doc.inline_shapes)}"

    all_text = "\n".join(p.text for p in doc.paragraphs)
    for tbl in doc.tables:
        for row in tbl.rows:
            all_text += "\n" + " ".join(c.text for c in row.cells)

    assert "$$" not in all_text and "**" not in all_text
    assert "TBD" not in all_text and "TODO" not in all_text
    comp = json.loads(Path("results/metrics/final_comparison.json").read_text(encoding="utf-8"))
    for row in comp["models"]:
        assert f"{row['macro_f1'] * 100:.2f}" in all_text
