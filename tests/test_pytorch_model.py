"""Tests for Cypher tokenizer round-trip, PyTorchCypherSeq2Seq forward/decode, and trainer."""

from __future__ import annotations

from pathlib import Path

import torch

from healing_cypher.config import ProjectConfig
from healing_cypher.cypher.parser import parse_cypher
from healing_cypher.data.dataset import build_and_validate_dataset
from healing_cypher.models.pytorch_seq2seq import PyTorchCypherSeq2Seq
from healing_cypher.models.tokenizer import detokenize_cypher, tokenize_cypher_text
from healing_cypher.training.pytorch_trainer import (
    build_training_vocabulary,
    train_pytorch_seq2seq,
)


def test_tokenizer_roundtrip_on_gold_queries() -> None:
    train_ex, test_ex = build_and_validate_dataset()
    for ex in train_ex[:15] + test_ex[:15]:
        toks = tokenize_cypher_text(ex.gold_cypher)
        rebuilt = detokenize_cypher(toks)
        ast = parse_cypher(rebuilt)
        assert len(ast.patterns) >= 1
        assert len(ast.return_items) >= 1


def test_pytorch_seq2seq_forward_and_checkpoint(tmp_path: Path) -> None:
    train_ex, _ = build_and_validate_dataset()
    subset = train_ex[:12]
    vocab = build_training_vocabulary(subset)
    model = PyTorchCypherSeq2Seq(
        vocab=vocab, embedding_dim=32, hidden_dim=64, num_layers=1, nhead=4
    )

    src_base = torch.randint(0, len(vocab), (2, 16))
    src_ext = src_base.clone()
    src_mask = torch.ones((2, 16), dtype=torch.bool)
    dec_in = torch.randint(0, len(vocab), (2, 8))
    dists = model(src_base, src_ext, src_mask, dec_in, max_oov_count=3)
    assert dists.shape == (2, 8, len(vocab) + 3)
    assert torch.allclose(dists.sum(dim=-1), torch.ones((2, 8)), atol=1e-4)

    ckpt = model.save_checkpoint(tmp_path / "test_model.pt")
    loaded = PyTorchCypherSeq2Seq.load_checkpoint(ckpt, device="cpu")
    cypher, meta = loaded.generate_cypher(
        subset[0].domain, subset[0].compact_schema, subset[0].question, device="cpu"
    )
    assert isinstance(cypher, str)
    assert meta["prompt_tokens"] > 0


def test_pytorch_trainer_short_run(tmp_path: Path) -> None:
    train_ex, _ = build_and_validate_dataset()
    subset = train_ex[:16]
    cfg = ProjectConfig()
    cfg.model.embedding_dim = 32
    cfg.model.hidden_dim = 64
    cfg.model.num_layers = 1
    cfg.training.epochs = 4
    cfg.training.batch_size = 8
    cfg.training.learning_rate = 0.005
    cfg.training.checkpoint_path = str(tmp_path / "mini.pt")

    model, history = train_pytorch_seq2seq(
        subset, cfg, device="cpu", history_csv_path=tmp_path / "hist.csv"
    )
    assert len(history) == 4
    assert history[-1].loss < history[0].loss
    assert (tmp_path / "mini.pt").exists()
    assert (tmp_path / "hist.csv").exists()
