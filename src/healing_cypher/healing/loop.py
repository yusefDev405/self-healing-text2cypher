"""Agentic schema-aware self-healing execution-feedback loop (N=3 max repair turns)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from healing_cypher.cypher.base import ErrorType, ExecutionResult, GraphExecutor
from healing_cypher.cypher.schema import GraphSchema
from healing_cypher.healing.repairer import SchemaAwareRepairer
from healing_cypher.healing.schema_diff import SchemaDiffAnalyzer, SchemaDiffReport


class HealingTurnRecord(BaseModel):
    """Per-turn telemetry recorded during the self-healing execution-feedback loop."""

    turn: int
    cypher: str
    success: bool
    error_type: ErrorType | None = None
    error_message: str = ""
    schema_diff_category: str = "none"
    schema_diff_summary: str = ""
    repair_applied: str = ""
    latency_ms: float = 0.0
    matched_bindings: int = 0
    row_count: int = 0


class HealingOutcome(BaseModel):
    """Final outcome and complete t=0..N trajectory for one Text-to-Cypher query."""

    initial_cypher: str
    final_cypher: str
    final_result: ExecutionResult
    repaired: bool
    turns_used: int
    trajectory: list[HealingTurnRecord] = Field(default_factory=list)


RepairCallback = Callable[[str, str, SchemaDiffReport, GraphSchema, int], str]


class SelfHealingLoop:
    """Iterative execution-feedback controller up to max_turns repair attempts."""

    def __init__(
        self,
        max_turns: int = 3,
        analyzer: SchemaDiffAnalyzer | None = None,
        repairer: SchemaAwareRepairer | None = None,
        allow_empty_result_repair: bool = True,
    ) -> None:
        self.max_turns = max_turns
        self.analyzer = analyzer or SchemaDiffAnalyzer()
        self.repairer = repairer or SchemaAwareRepairer()
        self.allow_empty_result_repair = allow_empty_result_repair

    def run(
        self,
        question: str,
        initial_cypher: str,
        executor: GraphExecutor,
        repair_callback: RepairCallback | None = None,
        entity_values: dict[str, dict[str, list[Any]]] | None = None,
    ) -> HealingOutcome:
        """Execute initial query and iteratively repair up to max_turns using schema diffs."""
        schema = executor.get_schema()
        if entity_values is None:
            entity_values = executor.list_entity_values()

        current_query = initial_cypher.strip()
        seen_queries: set[str] = set()
        trajectory: list[HealingTurnRecord] = []
        last_result = ExecutionResult(success=False, error_type="ExecutionError")

        for turn in range(self.max_turns + 1):
            seen_queries.add(current_query)
            res = executor.execute(current_query)
            last_result = res

            needs_empty_heal = (
                self.allow_empty_result_repair
                and res.success
                and res.matched_bindings == 0
            )
            query_healthy = res.success and not needs_empty_heal

            if query_healthy:
                trajectory.append(
                    HealingTurnRecord(
                        turn=turn,
                        cypher=current_query,
                        success=True,
                        error_type=None,
                        error_message="",
                        schema_diff_category="none",
                        schema_diff_summary="Executed cleanly with non-empty bindings.",
                        repair_applied="",
                        latency_ms=res.latency_ms,
                        matched_bindings=res.matched_bindings,
                        row_count=len(res.records),
                    )
                )
                return HealingOutcome(
                    initial_cypher=initial_cypher,
                    final_cypher=current_query,
                    final_result=res,
                    repaired=(turn > 0),
                    turns_used=turn,
                    trajectory=trajectory,
                )

            if res.error_type == "EmptyResult" and not self.allow_empty_result_repair:
                trajectory.append(
                    HealingTurnRecord(
                        turn=turn,
                        cypher=current_query,
                        success=False,
                        error_type=res.error_type,
                        error_message=res.error_message,
                        schema_diff_category="empty_result",
                        schema_diff_summary="Empty result repair disabled.",
                        latency_ms=res.latency_ms,
                        matched_bindings=res.matched_bindings,
                        row_count=0,
                    )
                )
                break

            diff = self.analyzer.analyze(
                current_query,
                res,
                schema,
                entity_values=entity_values,
            )

            next_query = ""
            if turn < self.max_turns:
                if repair_callback is not None:
                    next_query = repair_callback(
                        question, current_query, diff, schema, turn + 1
                    ).strip()
                else:
                    next_query = self.repairer.apply_repair(current_query, diff).strip()

            repair_desc = (
                diff.suggestions[0].rationale if diff.suggestions else "No concrete repair available."
            )
            trajectory.append(
                HealingTurnRecord(
                    turn=turn,
                    cypher=current_query,
                    success=False,
                    error_type=res.error_type or ("EmptyResult" if needs_empty_heal else "ExecutionError"),
                    error_message=res.error_message or "Matched 0 subgraph bindings.",
                    schema_diff_category=diff.error_category,
                    schema_diff_summary=diff.blocking_issue,
                    repair_applied=repair_desc if turn < self.max_turns else "",
                    latency_ms=res.latency_ms,
                    matched_bindings=res.matched_bindings,
                    row_count=len(res.records),
                )
            )

            if turn == self.max_turns or not next_query or next_query in seen_queries:
                break
            current_query = next_query

        return HealingOutcome(
            initial_cypher=initial_cypher,
            final_cypher=current_query,
            final_result=last_result,
            repaired=False,
            turns_used=len(trajectory) - 1,
            trajectory=trajectory,
        )
