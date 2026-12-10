"""Abstract executor interface and execution result container."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

from healing_cypher.cypher.schema import GraphSchema

ErrorType = Literal[
    "CypherSyntaxError",
    "SchemaHallucinationError",
    "EmptyResult",
    "ExecutionError",
]


class ExecutionResult(BaseModel):
    """Standardized result returned by both EmbeddedCypherEngine and LiveNeo4jBackend."""

    success: bool
    records: list[dict[str, Any]] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    error_type: ErrorType | None = None
    error_message: str = ""
    error_details: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0
    matched_bindings: int = 0


class GraphExecutor(ABC):
    """Common execution backend interface for embedded and live Neo4j graphs."""

    @abstractmethod
    def execute(self, query: str) -> ExecutionResult:
        """Execute a Cypher query and return structured records or typed error diagnostics."""

    @abstractmethod
    def get_schema(self) -> GraphSchema:
        """Return the active GraphSchema."""

    @abstractmethod
    def list_entity_values(self) -> dict[str, dict[str, list[Any]]]:
        """Return indexed property values per node label for entity-linking diagnostics."""
