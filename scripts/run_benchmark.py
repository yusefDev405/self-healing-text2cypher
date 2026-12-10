"""Train PyTorchCypherSeq2Seq and run the full evaluation benchmark + figure generation."""

from __future__ import annotations

import json
from pathlib import Path

from healing_cypher.config import load_config
from healing_cypher.data.dataset import build_and_validate_dataset, load_jsonl, save_jsonl
from healing_cypher.data.graphs import build_all_engines, load_graphs_json, save_graphs_json
from healing_cypher.eval.benchmark import run_local_benchmark
from healing_cypher.training.pytorch_trainer import train_pytorch_seq2seq


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "local_pytorch.yaml")

    graphs_path = root / cfg.data.graphs_path
    train_path = root / cfg.data.train_path
    test_path = root / cfg.data.test_path

    if not (graphs_path.exists() and train_path.exists() and test_path.exists()):
        engines = build_all_engines()
        save_graphs_json(graphs_path, engines)
        train_ex, test_ex = build_and_validate_dataset(engines)
        save_jsonl(train_path, train_ex)
        save_jsonl(test_path, test_ex)
    else:
        engines = load_graphs_json(graphs_path)
        train_ex = load_jsonl(train_path)
        test_ex = load_jsonl(test_path)

    # Resolve relative paths against repo root
    cfg.training.checkpoint_path = str(root / cfg.training.checkpoint_path)
    out_dir = root / cfg.evaluation.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    entity_cache = {dom: eng.list_entity_values() for dom, eng in engines.items()}
    print(f"Training PyTorchCypherSeq2Seq on {len(train_ex)} examples ({cfg.training.epochs} epochs)...", flush=True)
    model, history = train_pytorch_seq2seq(
        train_ex,
        cfg,
        history_csv_path=out_dir / "training_history.csv",
        entity_values_by_domain=entity_cache,
    )
    total_train_sec = sum(ep.elapsed_seconds for ep in history)
    print(
        f"Training finished in {total_train_sec:.2f}s | "
        f"Epoch 1 loss={history[0].loss:.4f} acc={history[0].token_accuracy:.4f} -> "
        f"Epoch {history[-1].epoch} loss={history[-1].loss:.4f} acc={history[-1].token_accuracy:.4f}"
    )

    print(f"Evaluating on {len(test_ex)} held-out test queries across 3 domains...")
    payload = run_local_benchmark(model, test_ex, engines, cfg, output_dir=out_dir)

    print("\n=== BENCHMARK SUMMARY ===")
    for s in payload["summaries"]:
        print(
            f"{s['system']:40s} | EX_t0={s['ex_t0']*100:5.1f}% -> EX_final={s['ex_final']*100:5.1f}% "
            f"| VSR={s['vsr_final']*100:5.1f}% | SHR={s['shr_final']*100:5.1f}% "
            f"| ERR={s['err_final']*100:5.1f}% | Turns={s['mean_repair_turns']:.2f} "
            f"| Lat={s['mean_latency_ms']:.2f}ms"
        )

    # Generate 300 DPI figures automatically
    from scripts.generate_figures import generate_all_figures

    figs = generate_all_figures(root)
    print("\nGenerated 300 DPI figures:")
    for f in figs:
        print(f"  - {f}")


if __name__ == "__main__":
    main()
