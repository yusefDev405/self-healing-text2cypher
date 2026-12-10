"""End-to-end benchmark runner comparing Zero-Shot, PyTorch Fine-Tuned, and Self-Healing ablations."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from healing_cypher.config import ProjectConfig
from healing_cypher.cypher.embedded_engine import EmbeddedCypherEngine
from healing_cypher.data.dataset import Text2CypherExample
from healing_cypher.eval.metrics import SystemSummary, TurnMetrics, execution_match
from healing_cypher.healing.loop import HealingOutcome, SelfHealingLoop
from healing_cypher.models.pytorch_seq2seq import PyTorchCypherSeq2Seq
from healing_cypher.models.zero_shot import ZeroShotPromptBaseline


def _ordered_flag(gold_cypher: str) -> bool:
    return "ORDER BY" in gold_cypher.upper()


def _evaluate_system(
    system_name: str,
    examples: list[Text2CypherExample],
    engines: dict[str, EmbeddedCypherEngine],
    gold_results: dict[str, Any],
    initial_predictions: dict[str, tuple[str, dict[str, Any]]],
    use_healing: bool,
    max_turns: int,
    allow_empty_repair: bool,
) -> tuple[SystemSummary, list[TurnMetrics], list[dict[str, Any]]]:
    loop = SelfHealingLoop(
        max_turns=max_turns if use_healing else 0,
        allow_empty_result_repair=allow_empty_repair,
    )

    per_query_logs: list[dict[str, Any]] = []
    # Track cumulative status at every turn t in 0..max_turns
    turn_states: dict[int, list[dict[str, Any]]] = {t: [] for t in range(max_turns + 1)}

    total_repair_turns = 0
    total_latency_ms = 0.0
    total_prompt_tok = 0
    total_comp_tok = 0
    domain_hits: dict[str, list[bool]] = defaultdict(list)
    init_err_counts: dict[str, int] = defaultdict(int)
    recov_err_counts: dict[str, int] = defaultdict(int)

    for ex in examples:
        engine = engines[ex.domain]
        gold_res = gold_results[ex.id]
        ordered = _ordered_flag(ex.gold_cypher)

        init_cypher, gen_meta = initial_predictions[ex.id]
        outcome: HealingOutcome = loop.run(
            question=ex.question,
            initial_cypher=init_cypher,
            executor=engine,
        )

        gen_latency = float(gen_meta.get("latency_ms", 0.0))
        exec_latency = sum(tr.latency_ms for tr in outcome.trajectory)
        q_latency = gen_latency + exec_latency
        total_latency_ms += q_latency
        total_repair_turns += outcome.turns_used
        total_prompt_tok += int(gen_meta.get("prompt_tokens", 0))
        total_comp_tok += int(gen_meta.get("completion_tokens", 0))

        # Compute turn-by-turn snapshot up to max_turns
        traj = outcome.trajectory
        last_tr = traj[-1]
        for t in range(max_turns + 1):
            tr = traj[t] if t < len(traj) else last_tr
            if tr.success:
                # Re-execute final/turn query if needed for EX check
                tr_res = outcome.final_result if tr is last_tr else engine.execute(tr.cypher)
                is_ex = execution_match(tr_res, gold_res, ordered=ordered)
            else:
                is_ex = False

            is_vsr = tr.error_type != "CypherSyntaxError"
            is_shr = tr.error_type == "SchemaHallucinationError"
            is_err = tr.error_type == "EmptyResult"
            turn_states[t].append(
                {
                    "ex": is_ex,
                    "vsr": is_vsr,
                    "shr": is_shr,
                    "err": is_err,
                    "latency_ms": gen_latency + sum(x.latency_ms for x in traj[: min(t + 1, len(traj))]),
                }
            )

        final_ex = execution_match(outcome.final_result, gold_res, ordered=ordered)
        domain_hits[ex.domain].append(final_ex)

        # Error classification at t=0 for recovery breakdown
        t0_tr = traj[0]
        if t0_tr.success:
            t0_res = engine.execute(t0_tr.cypher)
            t0_ex = execution_match(t0_res, gold_res, ordered=ordered)
            t0_bucket = "CorrectAtT0" if t0_ex else "SemanticMismatch"
        else:
            t0_bucket = t0_tr.error_type or "ExecutionError"
        init_err_counts[t0_bucket] += 1
        if t0_bucket != "CorrectAtT0" and final_ex:
            recov_err_counts[t0_bucket] += 1

        per_query_logs.append(
            {
                "id": ex.id,
                "system": system_name,
                "domain": ex.domain,
                "difficulty": ex.difficulty,
                "question": ex.question,
                "gold_cypher": ex.gold_cypher,
                "initial_cypher": init_cypher,
                "final_cypher": outcome.final_cypher,
                "t0_error_type": t0_bucket,
                "final_error_type": outcome.final_result.error_type,
                "ex_t0": turn_states[0][-1]["ex"],
                "ex_final": final_ex,
                "turns_used": outcome.turns_used,
                "latency_ms": round(q_latency, 3),
                "trajectory": [tr.model_dump() for tr in traj],
            }
        )

    n = max(1, len(examples))
    turn_metrics: list[TurnMetrics] = []
    for t in range(max_turns + 1):
        rows = turn_states[t]
        turn_metrics.append(
            TurnMetrics(
                system=system_name,
                turn=t,
                total=len(rows),
                ex_rate=round(sum(1 for r in rows if r["ex"]) / n, 4),
                vsr_rate=round(sum(1 for r in rows if r["vsr"]) / n, 4),
                shr_rate=round(sum(1 for r in rows if r["shr"]) / n, 4),
                err_rate=round(sum(1 for r in rows if r["err"]) / n, 4),
                mean_latency_ms=round(sum(r["latency_ms"] for r in rows) / n, 3),
            )
        )

    t0_m = turn_metrics[0]
    tf_m = turn_metrics[-1]
    summary = SystemSummary(
        system=system_name,
        total_queries=len(examples),
        ex_t0=t0_m.ex_rate,
        ex_final=tf_m.ex_rate,
        vsr_t0=t0_m.vsr_rate,
        vsr_final=tf_m.vsr_rate,
        shr_t0=t0_m.shr_rate,
        shr_final=tf_m.shr_rate,
        err_t0=t0_m.err_rate,
        err_final=tf_m.err_rate,
        mean_repair_turns=round(total_repair_turns / n, 3),
        mean_latency_ms=round(total_latency_ms / n, 3),
        mean_prompt_tokens=round(total_prompt_tok / n, 2),
        mean_completion_tokens=round(total_comp_tok / n, 2),
        estimated_cost_usd_per_1k=0.0,
        per_domain_ex_final={
            dom: round(sum(1 for x in vals if x) / max(1, len(vals)), 4)
            for dom, vals in sorted(domain_hits.items())
        },
        initial_error_counts=dict(init_err_counts),
        recovered_error_counts=dict(recov_err_counts),
    )
    return summary, turn_metrics, per_query_logs


def run_local_benchmark(
    model: PyTorchCypherSeq2Seq,
    test_examples: list[Text2CypherExample],
    engines: dict[str, EmbeddedCypherEngine],
    cfg: ProjectConfig,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate Zero-Shot, PyTorch Seq2Seq, and Self-Healing ablations on held-out test split."""
    out_path = Path(output_dir or cfg.evaluation.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Execute all gold queries once for exact ground-truth results
    gold_results = {ex.id: engines[ex.domain].execute(ex.gold_cypher) for ex in test_examples}

    # Generate initial t=0 predictions for ZeroShotPromptBaseline and PyTorchCypherSeq2Seq
    zero_shot = ZeroShotPromptBaseline()
    zs_preds: dict[str, tuple[str, dict[str, Any]]] = {}
    pt_preds: dict[str, tuple[str, dict[str, Any]]] = {}

    entity_cache = {dom: eng.list_entity_values() for dom, eng in engines.items()}
    for ex in test_examples:
        schema = engines[ex.domain].get_schema()
        zs_preds[ex.id] = zero_shot.generate_cypher(
            ex.question, schema, entity_values=entity_cache[ex.domain]
        )
        pt_preds[ex.id] = model.generate_cypher(
            ex.domain,
            ex.compact_schema,
            ex.question,
            entity_values=entity_cache[ex.domain],
        )

    systems_spec = [
        ("ZeroShot Baseline (t=0)", zs_preds, False),
        ("ZeroShot + Self-Healing (t=1..3)", zs_preds, True),
        ("PyTorch Seq2Seq Fine-Tuned (t=0)", pt_preds, False),
        ("PyTorch Seq2Seq + Self-Healing (t=1..3)", pt_preds, True),
    ]

    summaries: list[SystemSummary] = []
    all_turn_metrics: list[TurnMetrics] = []
    all_logs: list[dict[str, Any]] = []

    for sys_name, preds, heal_flag in systems_spec:
        summ, turns, logs = _evaluate_system(
            system_name=sys_name,
            examples=test_examples,
            engines=engines,
            gold_results=gold_results,
            initial_predictions=preds,
            use_healing=heal_flag,
            max_turns=cfg.healing.max_repair_turns,
            allow_empty_repair=cfg.healing.allow_empty_result_repair,
        )
        summaries.append(summ)
        all_turn_metrics.extend(turns)
        all_logs.extend(logs)

    payload = {
        "experiment_name": cfg.experiment_name,
        "seed": cfg.seed,
        "test_count": len(test_examples),
        "max_repair_turns": cfg.healing.max_repair_turns,
        "summaries": [s.model_dump() for s in summaries],
        "turn_trajectory": [tm.model_dump() for tm in all_turn_metrics],
    }

    with (out_path / "benchmark_results.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    with (out_path / "turn_trajectory.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["system", "turn", "total", "ex_rate", "vsr_rate", "shr_rate", "err_rate", "mean_latency_ms"]
        )
        for tm in all_turn_metrics:
            writer.writerow(
                [
                    tm.system,
                    tm.turn,
                    tm.total,
                    tm.ex_rate,
                    tm.vsr_rate,
                    tm.shr_rate,
                    tm.err_rate,
                    tm.mean_latency_ms,
                ]
            )

    with (out_path / "per_query_predictions.jsonl").open("w", encoding="utf-8") as fh:
        for row in all_logs:
            fh.write(json.dumps(row) + "\n")

    return payload
