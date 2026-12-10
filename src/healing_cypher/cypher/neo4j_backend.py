"""Live Neo4j 5 Bolt execution backend implementing GraphExecutor."""

from __future__ import annotations

import os
import time
from typing import Any

from healing_cypher.cypher.base import ExecutionResult, GraphExecutor
from healing_cypher.cypher.embedded_engine import EmbeddedCypherEngine
from healing_cypher.cypher.schema import GraphSchema


class LiveNeo4jBackend(GraphExecutor):
    """Neo4j 5 Bolt backend sharing the GraphExecutor contract with EmbeddedCypherEngine."""

    def __init__(
        self,
        schema: GraphSchema,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        database: str = "neo4j",
    ) -> None:
        self.schema = schema
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.getenv("NEO4J_USER", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD", "healing_cypher_dev")
        self.database = database
        self._driver: Any = None

    def _get_driver(self) -> Any:
        if self._driver is None:
            try:
                from neo4j import GraphDatabase
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "neo4j driver not installed. Install with: pip install -e '.[live]'"
                ) from exc
            self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
        return self._driver

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def get_schema(self) -> GraphSchema:
        return self.schema

    def load_from_embedded(self, engine: EmbeddedCypherEngine, clear_existing: bool = True) -> None:
        """Load nodes and relationships from an EmbeddedCypherEngine into Neo4j."""
        payload = engine.to_dict()
        driver = self._get_driver()
        with driver.session(database=self.database) as session:
            if clear_existing:
                session.run("MATCH (n) DETACH DELETE n")
            for node in payload["nodes"]:
                label = node["label"]
                props = dict(node["properties"])
                props["_node_id"] = node["id"]
                session.run(f"CREATE (n:`{label}` $props)", props=props)
            for edge in payload["edges"]:
                rel_type = edge["rel_type"]
                props = dict(edge["properties"])
                session.run(
                    f"""
                    MATCH (a {{_node_id: $src_id}}), (b {{_node_id: $tgt_id}})
                    CREATE (a)-[r:`{rel_type}` $props]->(b)
                    """,
                    src_id=edge["source_id"],
                    tgt_id=edge["target_id"],
                    props=props,
                )

    def execute(self, query: str) -> ExecutionResult:
        t0 = time.perf_counter()
        try:
            driver = self._get_driver()
            with driver.session(database=self.database) as session:
                result = session.run(query)
                columns = list(result.keys())
                records = [dict(rec.data()) for rec in result]
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            msg = str(exc)
            err_type = self._classify_neo4j_error(msg)
            return ExecutionResult(
                success=False,
                error_type=err_type,
                error_message=msg,
                latency_ms=latency_ms,
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        if not records:
            return ExecutionResult(
                success=False,
                records=[],
                columns=columns,
                error_type="EmptyResult",
                error_message="Neo4j query returned 0 rows.",
                latency_ms=latency_ms,
            )
        return ExecutionResult(
            success=True,
            records=records,
            columns=columns,
            latency_ms=latency_ms,
            matched_bindings=len(records),
        )

    def list_entity_values(self) -> dict[str, dict[str, list[Any]]]:
        values: dict[str, dict[str, list[Any]]] = {}
        try:
            driver = self._get_driver()
            with driver.session(database=self.database) as session:
                for label, spec in self.schema.nodes.items():
                    values[label] = {}
                    for prop in spec.properties:
                        res = session.run(
                            f"MATCH (n:`{label}`) WHERE n.`{prop}` IS NOT NULL "
                            f"RETURN DISTINCT n.`{prop}` AS val LIMIT 100"
                        )
                        values[label][prop] = [r["val"] for r in res]
        except Exception:
            return {}
        return values

    @staticmethod
    def _classify_neo4j_error(msg: str) -> str:
        lower = msg.lower()
        if "syntax" in lower or "invalid input" in lower:
            return "CypherSyntaxError"
        if any(
            kw in lower
            for kw in ("unknown label", "unknown relationship", "unknown property", "not defined")
        ):
            return "SchemaHallucinationError"
        return "ExecutionError"
