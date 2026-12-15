from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import RobertaConfig, RobertaForSequenceClassification

from src.config import ROBERTA_BASE_CACHE_DIR
from src.models.transformer_utils import (
    _offline_from_pretrained_kwargs,
    build_roberta_full_ft,
    count_parameters,
    predict_roberta_with_attention,
)


def test_requirements_pinned_and_from_pretrained_kwargs_compatible():
    req_lines = [
        line.strip()
        for line in Path("requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    for pkg in ("transformers", "peft", "gradio", "python-pptx"):
        matching = [l for l in req_lines if l.startswith(f"{pkg}==")]
        assert len(matching) == 1, f"{pkg} must be pinned with == in requirements.txt"
    kw = _offline_from_pretrained_kwargs(local_files_only=True)
    assert kw["local_files_only"] is True
    assert "use_kernels" in kw


def test_offline_local_roberta_disables_remote_kernels():
    if not (ROBERTA_BASE_CACHE_DIR / "config.json").exists():
        return
    model = build_roberta_full_ft(ROBERTA_BASE_CACHE_DIR, local_files_only=True)
    assert not getattr(model, "use_kernels", False)
    model.train()
    model.eval()


def test_lora_parameter_ratio_below_two_percent():
    cfg = RobertaConfig(num_labels=2)
    base = RobertaForSequenceClassification(cfg)
    full_stats = count_parameters(base)
    assert full_stats["trainable_pct"] == 100.0

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["query", "value"],
    )
    lora_model = get_peft_model(base, lora_cfg)
    lora_stats = count_parameters(lora_model)
    assert lora_stats["trainable_pct"] < 2.0
    assert lora_stats["trainable"] < full_stats["trainable"]


def test_predict_roberta_handles_long_and_empty_inputs():
    cfg = RobertaConfig(
        vocab_size=50265,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        num_labels=2,
        attn_implementation="eager",
    )
    model = RobertaForSequenceClassification(cfg)

    class DummyTok:
        def __call__(self, texts, padding=True, truncation=True, max_length=64, return_tensors="pt"):
            b = len(texts)
            seq_len = min(max_length, 10)
            ids = torch.ones((b, seq_len), dtype=torch.long)
            mask = torch.ones_like(ids)
            return {"input_ids": ids, "attention_mask": mask}

        def convert_ids_to_tokens(self, ids):
            return ["<s>"] + ["Ġword"] * (len(ids) - 2) + ["</s>"]

    res = predict_roberta_with_attention(
        model,
        DummyTok(),
        ["word " * 160, ""],
        device=torch.device("cpu"),
        max_len=64,
    )
    assert len(res) == 2
    assert all(0.0 <= r["prob"] <= 1.0 for r in res)
    assert all(abs(sum(r["weights"]) - 1.0) < 1e-4 for r in res)
