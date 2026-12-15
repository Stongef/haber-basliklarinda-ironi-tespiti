"""Train-only vocabulary, PyTorch sequence dataset, and padded batch collation."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.config import MAX_SEQ_LEN
from src.data_prep import preprocess_traditional


class Vocab:
    """Word-level vocabulary fit strictly on training data."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self, min_freq: int = 2, max_size: int | None = None) -> None:
        self.min_freq = min_freq
        self.max_size = max_size
        self.pad_id = 0
        self.unk_id = 1
        self.token_to_id: dict[str, int] = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.id_to_token: list[str] = [self.PAD_TOKEN, self.UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.id_to_token)

    def fit(self, texts: list[str]) -> "Vocab":
        counter: Counter[str] = Counter()
        for text in texts:
            if isinstance(text, str):
                counter.update(text.split())

        items = [(tok, cnt) for tok, cnt in counter.items() if cnt >= self.min_freq]
        items.sort(key=lambda x: (-x[1], x[0]))
        if self.max_size is not None:
            items = items[: max(0, self.max_size - 2)]

        self.token_to_id = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.id_to_token = [self.PAD_TOKEN, self.UNK_TOKEN]
        for tok, _ in items:
            if tok not in self.token_to_id:
                self.token_to_id[tok] = len(self.id_to_token)
                self.id_to_token.append(tok)
        return self

    def encode(self, text: str, max_len: int = MAX_SEQ_LEN) -> tuple[list[int], list[str]]:
        """Encode pre-tokenized traditional text into token IDs and display tokens (length >= 1)."""
        tokens = text.split()[:max_len] if isinstance(text, str) else []
        if not tokens:
            tokens = [self.UNK_TOKEN]
        ids = [self.token_to_id.get(tok, self.unk_id) for tok in tokens]
        return ids, tokens

    def encode_raw(self, raw_text: str, max_len: int = MAX_SEQ_LEN) -> tuple[list[int], list[str]]:
        """Apply traditional sarcasm-aware preprocessing before encoding."""
        return self.encode(preprocess_traditional(raw_text), max_len=max_len)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "min_freq": self.min_freq,
            "max_size": self.max_size,
            "id_to_token": self.id_to_token,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        payload = json.loads(path.read_text(encoding="utf-8"))
        vocab = cls(min_freq=payload["min_freq"], max_size=payload["max_size"])
        vocab.id_to_token = list(payload["id_to_token"])
        vocab.token_to_id = {tok: idx for idx, tok in enumerate(vocab.id_to_token)}
        return vocab


class HeadlineSequenceDataset(Dataset):
    """PyTorch Dataset of tokenized headline IDs and binary labels."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        vocab: Vocab,
        max_len: int = MAX_SEQ_LEN,
    ) -> None:
        self.encoded = [vocab.encode(t, max_len=max_len)[0] for t in texts]
        self.labels = [int(y) for y in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.encoded[idx], self.labels[idx]


def collate_sequence_batch(
    batch: list[tuple[list[int], int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length sequences in a batch with pad_id=0."""
    lengths = torch.tensor([len(seq) for seq, _ in batch], dtype=torch.long)
    max_len = int(lengths.max().item())
    input_ids = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.tensor([y for _, y in batch], dtype=torch.float32)
    for i, (seq, _) in enumerate(batch):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return input_ids, lengths, labels
