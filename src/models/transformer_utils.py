"""RoBERTa-base Full Fine-Tuning and LoRA (PEFT) builders, offline loaders, and attention inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import transformers
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerBase

from src.config import MAX_SEQ_LEN, ROBERTA_BASE_CACHE_DIR, ROBERTA_MODEL_NAME
from src.data_prep import preprocess_transformer


def _offline_from_pretrained_kwargs(
    local_files_only: bool = True,
    for_attention: bool = False,
    num_labels: int | None = None,
) -> dict[str, Any]:
    """Build version-safe from_pretrained kwargs (disables hub kernels on transformers>=5)."""
    kwargs: dict[str, Any] = {"local_files_only": local_files_only}
    if num_labels is not None:
        kwargs["num_labels"] = num_labels
    if for_attention:
        kwargs["attn_implementation"] = "eager"
    try:
        major = int(transformers.__version__.split(".")[0])
    except (ValueError, IndexError):
        major = 0
    if major >= 5:
        kwargs["use_kernels"] = False
    return kwargs


def count_parameters(model: nn.Module) -> dict[str, Any]:
    """Return total parameters, trainable parameters, and trainable percentage."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = round(100.0 * trainable / total, 4) if total > 0 else 0.0
    return {
        "total": int(total),
        "trainable": int(trainable),
        "trainable_pct": pct,
    }


def download_roberta_base_cache(
    model_name: str = ROBERTA_MODEL_NAME,
    cache_dir: Path = ROBERTA_BASE_CACHE_DIR,
) -> Path:
    """Download roberta-base weights and tokenizer locally for guaranteed offline training/demo."""
    if (cache_dir / "config.json").exists() and (cache_dir / "tokenizer_config.json").exists():
        return cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    tokenizer.save_pretrained(cache_dir)
    model.save_pretrained(cache_dir)
    return cache_dir


def build_roberta_full_ft(
    source: str | Path = ROBERTA_BASE_CACHE_DIR,
    local_files_only: bool = True,
) -> nn.Module:
    """Load RoBERTa-base with all parameters trainable (Full Fine-Tuning)."""
    kwargs = _offline_from_pretrained_kwargs(local_files_only=local_files_only, num_labels=2)
    model = AutoModelForSequenceClassification.from_pretrained(str(source), **kwargs)
    model.use_kernels = False
    return model


def build_roberta_lora(
    source: str | Path = ROBERTA_BASE_CACHE_DIR,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    target_modules: list[str] | None = None,
    local_files_only: bool = True,
) -> nn.Module:
    """Load RoBERTa-base wrapped with PEFT LoRA adapters on attention projections."""
    kwargs = _offline_from_pretrained_kwargs(local_files_only=local_files_only, num_labels=2)
    base = AutoModelForSequenceClassification.from_pretrained(str(source), **kwargs)
    base.use_kernels = False
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules or ["query", "value"],
    )
    return get_peft_model(base, lora_cfg)


def load_local_roberta_full_ft(
    checkpoint_dir: Path,
    device: torch.device,
    for_attention: bool = True,
) -> tuple[nn.Module, PreTrainedTokenizerBase]:
    """Load local Full-FT RoBERTa checkpoint strictly offline."""
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir), local_files_only=True)
    kwargs = _offline_from_pretrained_kwargs(local_files_only=True, for_attention=for_attention)
    model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint_dir), **kwargs).to(device)
    model.use_kernels = False
    model.eval()
    return model, tokenizer


def load_local_roberta_lora(
    checkpoint_dir: Path,
    base_model_dir: Path = ROBERTA_BASE_CACHE_DIR,
    device: torch.device | None = None,
    for_attention: bool = True,
) -> tuple[nn.Module, PreTrainedTokenizerBase]:
    """Load local LoRA adapter over local RoBERTa base cache strictly offline."""
    dev = device or torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir), local_files_only=True)
    kwargs = _offline_from_pretrained_kwargs(
        local_files_only=True, for_attention=for_attention, num_labels=2
    )
    base = AutoModelForSequenceClassification.from_pretrained(str(base_model_dir), **kwargs)
    base.use_kernels = False
    model = PeftModel.from_pretrained(base, str(checkpoint_dir), local_files_only=True).to(dev)
    model.eval()
    return model, tokenizer


def _merge_bpe_tokens_and_weights(
    raw_tokens: list[str],
    raw_weights: list[float],
) -> tuple[list[str], list[float]]:
    """Merge RoBERTa BPE subwords (Ġ prefix) into readable word-level tokens and normalized weights."""
    special = {"<s>", "</s>", "<pad>", "<mask>"}
    words: list[str] = []
    weights: list[float] = []
    for tok, w in zip(raw_tokens, raw_weights):
        if tok in special:
            continue
        is_new_word = tok.startswith("Ġ") or tok.startswith(" ") or not words
        clean_tok = tok.lstrip("Ġ ").strip()
        if not clean_tok:
            continue
        if is_new_word:
            words.append(clean_tok)
            weights.append(float(w))
        else:
            words[-1] = words[-1] + clean_tok
            weights[-1] += float(w)

    if not words:
        return ["<empty>"], [1.0]

    total = sum(weights)
    if total <= 1e-12:
        norm = [1.0 / len(words)] * len(words)
    else:
        norm = [w / total for w in weights]
    return words, norm


def predict_roberta_with_attention(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    device: torch.device,
    max_len: int = MAX_SEQ_LEN,
) -> list[dict[str, Any]]:
    """Predict sarcasm probabilities and word-level last-layer CLS attention weights."""
    model = model.to(device)
    model.eval()
    clean_texts = [preprocess_transformer(t) or " " for t in texts]
    enc = tokenizer(
        clean_texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
        )
        probs = torch.softmax(outputs.logits, dim=-1)[:, 1].cpu().tolist()
        attentions = getattr(outputs, "attentions", None)
        if attentions:
            # Last layer attention averaged across heads, from CLS (index 0) to all tokens
            last_attn = attentions[-1].mean(dim=1)[:, 0, :].cpu()
        else:
            last_attn = attention_mask.float().cpu()

    results: list[dict[str, Any]] = []
    ids_cpu = input_ids.cpu().tolist()
    mask_cpu = attention_mask.cpu().tolist()
    for i, prob in enumerate(probs):
        valid_len = int(sum(mask_cpu[i]))
        tok_ids = ids_cpu[i][:valid_len]
        raw_tokens = tokenizer.convert_ids_to_tokens(tok_ids)
        raw_weights = last_attn[i][:valid_len].tolist()
        words, weights = _merge_bpe_tokens_and_weights(raw_tokens, raw_weights)
        p = float(prob)
        results.append(
            {
                "prob": p,
                "label": int(p >= 0.5),
                "tokens": words,
                "weights": [float(x) for x in weights],
            }
        )
    return results
