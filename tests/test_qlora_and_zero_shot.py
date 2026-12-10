"""Tests for QLoRA config/formatting, ZeroShotPromptBaseline, and FrontierZeroShotClient."""

from __future__ import annotations

from pathlib import Path

import pytest

from healing_cypher.data.dataset import build_and_validate_dataset
from healing_cypher.data.graphs import build_academic_engine
from healing_cypher.models.frontier_api import FrontierZeroShotClient, strip_markdown_cypher
from healing_cypher.models.zero_shot import ZeroShotPromptBaseline, build_zero_shot_cypher_prompt
from healing_cypher.training.qlora_trainer import (
    MissingOptionalDependencyError,
    QLoRATrainer,
    build_qlora_spec,
    format_sft_example,
)


def test_zero_shot_baseline_and_prompt_builder() -> None:
    eng = build_academic_engine()
    zs = ZeroShotPromptBaseline(entity_values=eng.list_entity_values())
    prompt = build_zero_shot_cypher_prompt(
        "Which papers were written by Elena Rostova?", eng.get_schema()
    )
    assert "AcademicCitations" in prompt
    assert "AUTHORED" in prompt
    cypher, meta = zs.generate_cypher(
        "Which papers were written by Elena Rostova?",
        eng.get_schema(),
        entity_values=eng.list_entity_values(),
    )
    assert cypher.startswith("MATCH")
    assert "RETURN" in cypher
    assert meta["prompt_tokens"] > 10


def test_frontier_client_strip_fences_and_missing_key() -> None:
    raw = "```cypher\nMATCH (p:Paper) RETURN p.title\n```"
    assert strip_markdown_cypher(raw) == "MATCH (p:Paper) RETURN p.title"

    client = FrontierZeroShotClient(provider="openai", api_key="")
    assert client.is_configured() is False
    with pytest.raises(RuntimeError):
        client.generate_cypher("List papers", build_academic_engine().get_schema())


def test_qlora_configs_and_sft_formatting() -> None:
    root = Path(__file__).resolve().parents[1]
    for fname in ("qlora_qwen25_3b.yaml", "qlora_llama32_3b.yaml"):
        spec = build_qlora_spec(root / "configs" / fname)
        assert spec["quantization"]["bnb_4bit_quant_type"] == "nf4"
        assert spec["lora"]["r"] == 16

    train_ex, _ = build_and_validate_dataset()
    sft = format_sft_example(train_ex[0])
    assert "### Schema:" in sft["prompt"]
    assert train_ex[0].gold_cypher in sft["text"]

    # Gracefully verify optional dependency check when peft/bitsandbytes/trl are absent
    trainer = QLoRATrainer(root / "configs" / "qlora_qwen25_3b.yaml")
    try:
        import peft  # noqa: F401
        import trl  # noqa: F401
    except ImportError:
        with pytest.raises(MissingOptionalDependencyError):
            trainer.train(train_ex[:2])
