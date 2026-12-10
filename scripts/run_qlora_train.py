"""Launch 4-bit NF4 QLoRA fine-tuning (Qwen-2.5-3B or Llama-3.2-3B) on a CUDA GPU."""

from __future__ import annotations

import argparse
from pathlib import Path

from healing_cypher.data.dataset import load_jsonl
from healing_cypher.training.qlora_trainer import QLoRATrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QLoRA Text-to-Cypher fine-tuning")
    parser.add_argument(
        "--config",
        default="configs/qlora_qwen25_3b.yaml",
        help="Path to QLoRA YAML configuration",
    )
    parser.add_argument(
        "--train-path",
        default="data/train.jsonl",
        help="Path to training JSONL dataset",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    train_examples = load_jsonl(root / args.train_path)
    trainer = QLoRATrainer(root / args.config)
    out_dir = trainer.train(train_examples)
    print(f"QLoRA adapter saved to {out_dir}")


if __name__ == "__main__":
    main()
