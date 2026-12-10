"""Command-line interface for healing_cypher."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from healing_cypher.config import load_config
from healing_cypher.data.dataset import build_and_validate_dataset, load_jsonl, save_jsonl
from healing_cypher.data.graphs import build_all_engines, load_graphs_json, save_graphs_json
from healing_cypher.eval.benchmark import run_local_benchmark
from healing_cypher.training.pytorch_trainer import train_pytorch_seq2seq


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="healing-cypher",
        description="Self-healing Text-to-Cypher for GraphRAG CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("benchmark", help="Train PyTorch Seq2Seq and run full benchmark")
    p_bench.add_argument("--config", default="configs/local_pytorch.yaml")

    p_data = sub.add_parser("generate-data", help="Generate and verify dataset files")
    p_data.add_argument("--out-dir", default="data")

    args = parser.parse_args()
    if args.command == "generate-data":
        out = Path(args.out_dir)
        engines = build_all_engines()
        save_graphs_json(out / "graphs.json", engines)
        tr, te = build_and_validate_dataset(engines)
        save_jsonl(out / "train.jsonl", tr)
        save_jsonl(out / "test.jsonl", te)
        print(f"Generated {len(tr)} train and {len(te)} test examples in {out}")
    elif args.command == "benchmark":
        cfg = load_config(args.config)
        engines = load_graphs_json(cfg.data.graphs_path)
        train_ex = load_jsonl(cfg.data.train_path)
        test_ex = load_jsonl(cfg.data.test_path)
        model, history = train_pytorch_seq2seq(
            train_ex,
            cfg,
            history_csv_path=Path(cfg.evaluation.output_dir) / "training_history.csv",
        )
        res = run_local_benchmark(model, test_ex, engines, cfg)
        print(f"Final train loss: {history[-1].loss:.4f} | acc: {history[-1].token_accuracy:.4f}")
        print(json.dumps(res["summaries"], indent=2))


if __name__ == "__main__":
    main()
