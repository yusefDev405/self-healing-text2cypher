"""Tests for multi-domain dataset integrity, execution_match, and benchmark evaluation."""

from __future__ import annotations

from pathlib import Path

from healing_cypher.config import ProjectConfig
from healing_cypher.data.dataset import build_and_validate_dataset
from healing_cypher.data.graphs import build_academic_engine, build_all_engines
from healing_cypher.eval.benchmark import run_local_benchmark
from healing_cypher.eval.metrics import execution_match
from healing_cypher.training.pytorch_trainer import train_pytorch_seq2seq


def test_dataset_size_split_and_gold_execution() -> None:
    engines = build_all_engines()
    train_ex, test_ex = build_and_validate_dataset(engines)
    assert len(train_ex) + len(test_ex) >= 220
    assert len(train_ex) == 255
    assert len(test_ex) == 75
    assert {ex.domain for ex in train_ex} == {"AcademicCitations", "EnterpriseOrg", "BiomedicalKG"}
    assert {ex.domain for ex in test_ex} == {"AcademicCitations", "EnterpriseOrg", "BiomedicalKG"}


def test_execution_match_ordered_vs_unordered() -> None:
    eng = build_academic_engine()
    r1 = eng.execute("MATCH (v:Venue) RETURN v.name ORDER BY v.name ASC")
    r2 = eng.execute("MATCH (v:Venue) RETURN v.name AS venue_name ORDER BY v.name DESC")
    assert execution_match(r1, r2, ordered=False) is True
    assert execution_match(r1, r2, ordered=True) is False


def test_mini_end_to_end_benchmark(tmp_path: Path) -> None:
    engines = build_all_engines()
    train_ex, test_ex = build_and_validate_dataset(engines)
    cfg = ProjectConfig()
    cfg.model.embedding_dim = 32
    cfg.model.hidden_dim = 64
    cfg.model.num_layers = 1
    cfg.training.epochs = 2
    cfg.training.batch_size = 8
    cfg.training.checkpoint_path = str(tmp_path / "mini.pt")

    model, _ = train_pytorch_seq2seq(train_ex[:12], cfg, device="cpu")
    payload = run_local_benchmark(model, test_ex[:6], engines, cfg, output_dir=tmp_path)
    assert len(payload["summaries"]) == 4
    assert (tmp_path / "benchmark_results.json").exists()
    assert (tmp_path / "turn_trajectory.csv").exists()
    assert (tmp_path / "per_query_predictions.jsonl").exists()
