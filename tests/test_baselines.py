import torch

from src.datasets import Vocab
from src.models.bilstm import (
    BiLSTMAttentionClassifier,
    BiLSTMClassifier,
    predict_bilstm_attention,
)
from src.models.mlp import TfidfMLP


def test_vocab_fit_and_unk_handling():
    vocab = Vocab(min_freq=2).fit(["great day great", "bad news"])
    assert vocab.pad_id == 0 and vocab.unk_id == 1
    assert "great" in vocab.token_to_id
    assert "bad" not in vocab.token_to_id
    ids, toks = vocab.encode("unseenword", max_len=8)
    assert ids == [vocab.unk_id] and toks == ["unseenword"]


def test_bilstm_attention_padding_mask_and_edge_cases():
    model = BiLSTMAttentionClassifier(
        vocab_size=20, embed_dim=16, hidden_dim=16, num_layers=2, dropout=0.1
    )
    model.eval()
    input_ids = torch.tensor([[2, 3, 4, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.long)
    lengths = torch.tensor([3, 1], dtype=torch.long)
    logits, weights = model(input_ids, lengths)
    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()
    assert torch.allclose(weights.sum(dim=1), torch.ones(2), atol=1e-5)
    assert (weights[0, 3:] == 0).all()
    assert abs(weights[1, 0].item() - 1.0) < 1e-5 and (weights[1, 1:] == 0).all()


def test_predict_bilstm_attention_single_and_all_unk():
    vocab = Vocab(min_freq=1).fit(["hello world"])
    model = BiLSTMAttentionClassifier(vocab_size=len(vocab), embed_dim=16, hidden_dim=16)
    res = predict_bilstm_attention(
        model, vocab, ["zzzzzz", "hello"], device=torch.device("cpu")
    )
    assert len(res) == 2
    assert 0.0 <= res[0]["prob"] <= 1.0 and abs(sum(res[0]["weights"]) - 1.0) < 1e-4
    assert len(res[0]["tokens"]) == len(res[0]["weights"]) == 1


def test_bilstm_and_mlp_forward_shapes():
    bilstm = BiLSTMClassifier(vocab_size=20, embed_dim=16, hidden_dim=16)
    out = bilstm(torch.tensor([[2, 3, 0]]), torch.tensor([2]))
    assert out.shape == (1,)
    mlp = TfidfMLP(input_dim=32)
    assert mlp(torch.randn(4, 32)).shape == (4,)
