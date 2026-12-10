"""Generate and validate data/graphs.json, data/train.jsonl, and data/test.jsonl."""

from __future__ import annotations

from pathlib import Path

from healing_cypher.data.dataset import build_and_validate_dataset, save_jsonl
from healing_cypher.data.graphs import build_all_engines, save_graphs_json


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    engines = build_all_engines()
    graphs_path = save_graphs_json(root / "data" / "graphs.json", engines)
    train_examples, test_examples = build_and_validate_dataset(engines)
    train_path = save_jsonl(root / "data" / "train.jsonl", train_examples)
    test_path = save_jsonl(root / "data" / "test.jsonl", test_examples)
    print(f"Saved graphs to {graphs_path}")
    print(f"Verified & saved {len(train_examples)} train examples -> {train_path}")
    print(f"Verified & saved {len(test_examples)} test examples -> {test_path}")


if __name__ == "__main__":
    main()
