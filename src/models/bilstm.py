"""From-scratch BiLSTM and custom BiLSTM + Additive Self-Attention models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.config import MAX_SEQ_LEN
from src.datasets import Vocab


def _build_padding_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """Return boolean mask of shape (B, T) with True on valid (non-pad) positions."""
    positions = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return positions < lengths.unsqueeze(1)


class BiLSTMClassifier(nn.Module):
    """From-scratch 2-layer BiLSTM with masked mean + max pooling."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.config = {
            "vocab_size": vocab_size,
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "pad_id": pad_id,
        }
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.embed_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        max_len = input_ids.size(1)
        emb = self.embed_drop(self.embedding(input_ids))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        outputs, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=max_len)

        mask = _build_padding_mask(lengths, max_len)
        mask_f = mask.unsqueeze(-1).float()
        mean_pool = (outputs * mask_f).sum(dim=1) / lengths.clamp(min=1).unsqueeze(-1).float()
        max_pool = outputs.masked_fill(~mask.unsqueeze(-1), -1e9).max(dim=1).values
        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        return self.head(pooled).squeeze(-1)


class AdditiveSelfAttention(nn.Module):
    """Bahdanau / Additive Self-Attention layer producing interpretable token weights."""

    def __init__(self, hidden_dim: int, attn_dim: int | None = None) -> None:
        super().__init__()
        mid = attn_dim or hidden_dim
        self.proj = nn.Linear(hidden_dim, mid)
        self.v = nn.Linear(mid, 1, bias=False)

    def forward(self, outputs: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # outputs: (B, T, H), mask: (B, T) bool
        energy = torch.tanh(self.proj(outputs))
        scores = self.v(energy).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=-1)
        weights = weights * mask.float()
        weight_sums = weights.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        weights = weights / weight_sums
        context = torch.bmm(weights.unsqueeze(1), outputs).squeeze(1)
        return context, weights


class BiLSTMAttentionClassifier(nn.Module):
    """Custom PyTorch BiLSTM + Additive Self-Attention returning logits and token weights."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.config = {
            "vocab_size": vocab_size,
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "pad_id": pad_id,
        }
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.embed_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = AdditiveSelfAttention(hidden_dim * 2, attn_dim=hidden_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, input_ids: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = input_ids.size(1)
        emb = self.embed_drop(self.embedding(input_ids))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        outputs, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=max_len)

        mask = _build_padding_mask(lengths, max_len)
        context, attn_weights = self.attention(outputs, mask)
        logits = self.head(context).squeeze(-1)
        return logits, attn_weights


def load_bilstm_checkpoint(
    checkpoint_dir: Path,
    with_attention: bool,
    device: torch.device,
) -> tuple[nn.Module, Vocab]:
    """Load saved BiLSTM or BiLSTM+Attention checkpoint and train vocabulary offline."""
    vocab = Vocab.load(checkpoint_dir / "vocab.json")
    ckpt = torch.load(checkpoint_dir / "model.pt", map_location=device, weights_only=True)
    cls = BiLSTMAttentionClassifier if with_attention else BiLSTMClassifier
    model = cls(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, vocab


def predict_bilstm(
    model: BiLSTMClassifier,
    vocab: Vocab,
    texts: list[str],
    device: torch.device,
    max_len: int = MAX_SEQ_LEN,
    already_preprocessed: bool = False,
) -> list[dict[str, Any]]:
    """Run inference for plain BiLSTM and return unified prediction dicts."""
    model = model.to(device)
    model.eval()
    encoded_pairs = [
        vocab.encode(t, max_len=max_len) if already_preprocessed else vocab.encode_raw(t, max_len=max_len)
        for t in texts
    ]
    lengths = torch.tensor([len(ids) for ids, _ in encoded_pairs], dtype=torch.long)
    batch_max = int(lengths.max().item())
    input_ids = torch.zeros((len(encoded_pairs), batch_max), dtype=torch.long)
    for i, (ids, _) in enumerate(encoded_pairs):
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)

    with torch.no_grad():
        logits = model(input_ids.to(device), lengths.to(device))
        probs = torch.sigmoid(logits).cpu().tolist()

    return [{"prob": float(p), "label": int(float(p) >= 0.5)} for p in probs]


def predict_bilstm_attention(
    model: BiLSTMAttentionClassifier,
    vocab: Vocab,
    texts: list[str],
    device: torch.device,
    max_len: int = MAX_SEQ_LEN,
    already_preprocessed: bool = False,
) -> list[dict[str, Any]]:
    """Run inference and return unified prediction dicts with word-level attention weights."""
    model = model.to(device)
    model.eval()
    encoded_pairs = [
        vocab.encode(t, max_len=max_len) if already_preprocessed else vocab.encode_raw(t, max_len=max_len)
        for t in texts
    ]
    lengths = torch.tensor([len(ids) for ids, _ in encoded_pairs], dtype=torch.long)
    batch_max = int(lengths.max().item())
    input_ids = torch.zeros((len(encoded_pairs), batch_max), dtype=torch.long)
    for i, (ids, _) in enumerate(encoded_pairs):
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)

    with torch.no_grad():
        logits, weights = model(input_ids.to(device), lengths.to(device))
        probs = torch.sigmoid(logits).cpu().tolist()
        weights_list = weights.cpu().tolist()

    results = []
    for i, (_, tokens) in enumerate(encoded_pairs):
        prob = float(probs[i])
        n_tok = len(tokens)
        w = [float(x) for x in weights_list[i][:n_tok]]
        results.append(
            {
                "prob": prob,
                "label": int(prob >= 0.5),
                "tokens": tokens,
                "weights": w,
            }
        )
    return results
