"""Execution-based metrics and turn-by-turn evaluation helpers for Text-to-Cypher."""

from __future__ import annotations

from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from healing_cypher.cypher.base import ExecutionResult


def _norm_val(val: Any) -> Any:
    if isinstance(val, float):
        return round(val, 4)
    if isinstance(val, list):
        return tuple(_norm_val(x) for x in val)
    if isinstance(val, dict):
        return tuple((k, _norm_val(val[k])) for k in sorted(val.keys()))
    return val


def _records_to_tuples(records: list[dict[str, Any]], columns: list[str]) -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = []
    for rec in records:
        if columns:
            vals = tuple(_norm_val(rec.get(c)) for c in columns)
        else:
            vals = tuple(_norm_val(v) for v in rec.values())
        rows.append(vals)
    return rows


def execution_match(
    pred: ExecutionResult,
    gold: ExecutionResult,
    ordered: bool = False,
) -> bool:
    """Return True if pred executes cleanly and matches gold result tuples."""
    if not pred.success or not gold.success:
        return False
    if pred.matched_bindings == 0 and gold.matched_bindings > 0:
        return False

    pred_rows = _records_to_tuples(pred.records, pred.columns)
    gold_rows = _records_to_tuples(gold.records, gold.columns)
    if len(pred_rows) != len(gold_rows):
        return False
    if ordered:
        return pred_rows == gold_rows
    return Counter(pred_rows) == Counter(gold_rows)


class TurnMetrics(BaseModel):
    system: str
    turn: int
    total: int
    ex_rate: float
    vsr_rate: float
    shr_rate: float
    err_rate: float
    mean_latency_ms: float


class SystemSummary(BaseModel):
    system: str
    total_queries: int
    ex_t0: float
    ex_final: float
    vsr_t0: float
    vsr_final: float
    shr_t0: float
    shr_final: float
    err_t0: float
    err_final: float
    mean_repair_turns: float
    mean_latency_ms: float
    mean_prompt_tokens: float
    mean_completion_tokens: float
    estimated_cost_usd_per_1k: float
    per_domain_ex_final: dict[str, float] = Field(default_factory=dict)
    initial_error_counts: dict[str, int] = Field(default_factory=dict)
    recovered_error_counts: dict[str, int] = Field(default_factory=dict)
