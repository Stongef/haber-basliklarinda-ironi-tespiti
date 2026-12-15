from pathlib import Path
from pptx import Presentation


def test_presentation_strictly_ten_slides_and_syllabus_compliant():
    path = Path("presentation/sunum.pptx")
    assert path.exists()
    prs = Presentation(str(path))
    assert len(prs.slides) == 10

    def _slide_text(slide) -> str:
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                parts.append(shape.text)
            if shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        parts.append(cell.text)
        return " ".join(parts)

    per_slide = [_slide_text(s) for s in prs.slides]
    assert any(shape.has_table for shape in prs.slides[0].shapes)
    assert "Görev" in per_slide[0]
    assert "Üye 1" in per_slide[0] and "Üye 2" in per_slide[0] and "Üye 3" in per_slide[0]

    joined = "\n".join(per_slide)
    assert "TBD" not in joined and "TODO" not in joined and "XX%" not in joined
    for keyword in ["Problem", "Çalışmalar", "Çözüm", "Sonuç", "Demo", "LoRA", "BiLSTM"]:
        assert keyword in joined
