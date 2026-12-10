"""Configuration models and YAML loader for healing_cypher."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    graphs_path: str = "data/graphs.json"
    train_path: str = "data/train.jsonl"
    test_path: str = "data/test.jsonl"
    train_per_domain: int = 55
    test_per_domain: int = 25


class ModelConfig(BaseModel):
    architecture: str = "bigru_pointer_seq2seq"
    embedding_dim: int = 96
    hidden_dim: int = 192
    num_layers: int = 1
    dropout: float = 0.15
    max_src_len: int = 192
    max_tgt_len: int = 64
    use_copy_gate: bool = True


class TrainingConfig(BaseModel):
    epochs: int = 75
    batch_size: int = 32
    learning_rate: float = 0.004
    weight_decay: float = 0.0001
    teacher_forcing_start: float = 0.95
    teacher_forcing_end: float = 0.65
    grad_clip: float = 1.0
    label_smoothing: float = 0.0
    checkpoint_path: str = "checkpoints/pytorch_seq2seq.pt"


class HealingConfig(BaseModel):
    max_repair_turns: int = 3
    allow_empty_result_repair: bool = True
    enable_entity_fuzzy_hint: bool = True


class EvaluationConfig(BaseModel):
    output_dir: str = "results"
    figures_dir: str = "figures"


class ProjectConfig(BaseModel):
    experiment_name: str = "local_pytorch_seq2seq_benchmark"
    seed: int = 42
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    healing: HealingConfig = Field(default_factory=HealingConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)


def load_config(path: str | Path) -> ProjectConfig:
    """Load a ProjectConfig from a YAML file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}
    return ProjectConfig.model_validate(raw)
