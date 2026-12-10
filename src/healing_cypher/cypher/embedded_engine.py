"""In-memory NetworkX-backed Cypher parser, schema validator, and query executor."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Any

import networkx as nx

from healing_cypher.cypher.base import ExecutionResult, GraphExecutor
from healing_cypher.cypher.parser import (
    BinaryExpr,
    CypherQueryAST,
    CypherSyntaxException,
    Expr,
    FuncExpr,
    ListExpr,
    LiteralExpr,
    NodePattern,
    PathPattern,
    PropExpr,
    RelPattern,
    ReturnItem,
    UnaryExpr,
    VarExpr,
    format_expr,
    parse_cypher,
)
from healing_cypher.cypher.schema import GraphSchema, NodeSpec, RelationshipSpec


class SchemaHallucinationException(Exception):
    """Raised when a syntactically valid Cypher query violates the target GraphSchema."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


@dataclass(frozen=True)
class GraphNode:
    node_id: str
    label: str
    properties: dict[str, Any]


@dataclass(frozen=True)
class GraphEdge:
    edge_id: str
    rel_type: str
    source_id: str
    target_id: str
    properties: dict[str, Any]


class EmbeddedCypherEngine(GraphExecutor):
    """Strict openCypher subset engine backed by a NetworkX MultiDiGraph."""

    def __init__(self, schema: GraphSchema) -> None:
        self.schema = schema
        self.graph = nx.MultiDiGraph()
        self._nodes: dict[str, GraphNode] = {}
        self._nodes_by_label: dict[str, list[str]] = {lbl: [] for lbl in schema.all_labels()}
        self._edges: list[GraphEdge] = []

    def add_node(self, node_id: str, label: str, properties: dict[str, Any] | None = None) -> None:
        if label not in self.schema.nodes:
            raise ValueError(f"Unknown label '{label}' for domain '{self.schema.domain}'.")
        props = dict(properties or {})
        node = GraphNode(node_id=node_id, label=label, properties=props)
        self._nodes[node_id] = node
        self._nodes_by_label.setdefault(label, []).append(node_id)
        self.graph.add_node(node_id, label=label, properties=props)

    def add_edge(
        self,
        edge_id: str,
        rel_type: str,
        source_id: str,
        target_id: str,
        properties: dict[str, Any] | None = None,
    ) -> None:
        if source_id not in self._nodes or target_id not in self._nodes:
            raise ValueError(f"Both endpoints '{source_id}' and '{target_id}' must exist.")
        src_label = self._nodes[source_id].label
        tgt_label = self._nodes[target_id].label
        valid = any(
            r.rel_type == rel_type and r.source_label == src_label and r.target_label == tgt_label
            for r in self.schema.relationships
        )
        if not valid:
            raise ValueError(
                f"Edge (:{src_label})-[:{rel_type}]->(:{tgt_label}) violates schema for {self.schema.domain}."
            )
        props = dict(properties or {})
        edge = GraphEdge(
            edge_id=edge_id,
            rel_type=rel_type,
            source_id=source_id,
            target_id=target_id,
            properties=props,
        )
        self._edges.append(edge)
        self.graph.add_edge(
            source_id,
            target_id,
            key=edge_id,
            rel_type=rel_type,
            properties=props,
            edge_obj=edge,
        )

    def get_schema(self) -> GraphSchema:
        return self.schema

    def list_entity_values(self) -> dict[str, dict[str, list[Any]]]:
        """Return unique observed property values grouped by node label and property."""
        index: dict[str, dict[str, set[Any]]] = {
            lbl: {prop: set() for prop in spec.properties}
            for lbl, spec in self.schema.nodes.items()
        }
        for node in self._nodes.values():
            lbl_map = index.setdefault(node.label, {})
            for k, v in node.properties.items():
                if isinstance(v, (str, int, float, bool)):
                    lbl_map.setdefault(k, set()).add(v)
        return {
            lbl: {k: sorted(vals, key=lambda x: str(x)) for k, vals in props.items()}
            for lbl, props in index.items()
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema.model_dump(),
            "nodes": [
                {"id": n.node_id, "label": n.label, "properties": n.properties}
                for n in self._nodes.values()
            ],
            "edges": [
                {
                    "id": e.edge_id,
                    "rel_type": e.rel_type,
                    "source_id": e.source_id,
                    "target_id": e.target_id,
                    "properties": e.properties,
                }
                for e in self._edges
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EmbeddedCypherEngine:
        schema = GraphSchema.model_validate(payload["schema"])
        engine = cls(schema=schema)
        for n in payload.get("nodes", []):
            engine.add_node(n["id"], n["label"], n.get("properties", {}))
        for e in payload.get("edges", []):
            engine.add_edge(
                e["id"],
                e["rel_type"],
                e["source_id"],
                e["target_id"],
                e.get("properties", {}),
            )
        return engine

    # ----------------------------- Public Execution -----------------------------

    def execute(self, query: str) -> ExecutionResult:
        t0 = time.perf_counter()
        try:
            ast = parse_cypher(query)
        except CypherSyntaxException as exc:
            return ExecutionResult(
                success=False,
                error_type="CypherSyntaxError",
                error_message=exc.message,
                error_details={"subtype": exc.subtype, "position": exc.position},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        try:
            var_node_labels, var_rel_types = self._validate_schema(ast)
        except SchemaHallucinationException as exc:
            return ExecutionResult(
                success=False,
                error_type="SchemaHallucinationError",
                error_message=exc.message,
                error_details=exc.details,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        try:
            bindings = self._match_all_patterns(ast.patterns)
            if ast.where is not None:
                bindings = [b for b in bindings if self._eval_bool(ast.where, b)]
            matched_bindings = len(bindings)
            columns, records = self._evaluate_return(ast, bindings, var_node_labels, var_rel_types)
        except Exception as exc:  # pragma: no cover - defensive fallback
            return ExecutionResult(
                success=False,
                error_type="ExecutionError",
                error_message=str(exc),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        if len(records) == 0:
            return ExecutionResult(
                success=False,
                records=[],
                columns=columns,
                error_type="EmptyResult",
                error_message="Query executed cleanly against schema but returned 0 rows.",
                error_details={"matched_bindings": matched_bindings},
                latency_ms=latency_ms,
                matched_bindings=matched_bindings,
            )

        return ExecutionResult(
            success=True,
            records=records,
            columns=columns,
            error_type=None,
            error_message="",
            latency_ms=latency_ms,
            matched_bindings=matched_bindings,
        )

    # ----------------------------- Schema Validator -----------------------------

    def _validate_schema(
        self, ast: CypherQueryAST
    ) -> tuple[dict[str, str | None], dict[str, list[str]]]:
        var_node_labels: dict[str, str | None] = {}
        var_rel_types: dict[str, list[str]] = {}
        all_labels = set(self.schema.all_labels())
        all_rels = set(self.schema.all_rel_types())

        # Pass 1: Validate node labels and collect variable->label bindings
        for pat in ast.patterns:
            for np in pat.nodes:
                if np.label is not None and np.label not in all_labels:
                    raise SchemaHallucinationException(
                        f"Unknown node label ':{np.label}' not in {self.schema.domain} schema.",
                        details={
                            "subtype": "unknown_label",
                            "label": np.label,
                            "var": np.var,
                            "inline_props": list(np.properties.keys()),
                        },
                    )
                if np.var:
                    if np.var in var_node_labels and var_node_labels[np.var] is not None:
                        if np.label is not None and var_node_labels[np.var] != np.label:
                            raise SchemaHallucinationException(
                                f"Conflicting labels '{var_node_labels[np.var]}' and '{np.label}' for variable '{np.var}'.",
                                details={
                                    "subtype": "conflicting_label",
                                    "var": np.var,
                                    "label": np.label,
                                    "existing_label": var_node_labels[np.var],
                                },
                            )
                    else:
                        var_node_labels[np.var] = np.label
                    if np.label is not None:
                        var_node_labels[np.var] = np.label

            # Validate inline node properties once label is resolved
            for np in pat.nodes:
                eff_label = np.label or (var_node_labels.get(np.var) if np.var else None)
                if eff_label is not None:
                    valid_props = self.schema.node_properties(eff_label)
                    for prop in np.properties:
                        if prop not in valid_props:
                            raise SchemaHallucinationException(
                                f"Unknown property '{prop}' on node label ':{eff_label}'.",
                                details={
                                    "subtype": "unknown_property",
                                    "owner_type": "node",
                                    "label": eff_label,
                                    "property": prop,
                                    "var": np.var,
                                    "inline": True,
                                },
                            )

        # Pass 2: Validate relationship types, directions, and endpoint labels
        for pat in ast.patterns:
            for idx, rp in enumerate(pat.rels):
                left_node = pat.nodes[idx]
                right_node = pat.nodes[idx + 1]
                left_lbl = left_node.label or (
                    var_node_labels.get(left_node.var) if left_node.var else None
                )
                right_lbl = right_node.label or (
                    var_node_labels.get(right_node.var) if right_node.var else None
                )

                for rt in rp.rel_types:
                    if rt not in all_rels:
                        raise SchemaHallucinationException(
                            f"Unknown relationship type ':{rt}' not in {self.schema.domain} schema.",
                            details={
                                "subtype": "unknown_relationship",
                                "rel_type": rt,
                                "src_label": left_lbl,
                                "tgt_label": right_lbl,
                                "direction": rp.direction,
                            },
                        )

                    # Direction & endpoint check
                    specs = self.schema.find_rel_specs(rt)
                    if rp.direction == "OUT":
                        fwd_ok = any(
                            (left_lbl is None or s.source_label == left_lbl)
                            and (right_lbl is None or s.target_label == right_lbl)
                            for s in specs
                        )
                        if not fwd_ok:
                            rev_ok = any(
                                (right_lbl is None or s.source_label == right_lbl)
                                and (left_lbl is None or s.target_label == left_lbl)
                                for s in specs
                            )
                            if rev_ok:
                                raise SchemaHallucinationException(
                                    f"Inverted direction for ':{rt}': schema forbids (:{left_lbl})-[:{rt}]->(:{right_lbl}); expected (:{right_lbl})-[:{rt}]->(:{left_lbl}).",
                                    details={
                                        "subtype": "inverted_direction",
                                        "rel_type": rt,
                                        "src_label": left_lbl,
                                        "tgt_label": right_lbl,
                                        "direction": rp.direction,
                                        "expected_direction": "IN",
                                    },
                                )
                            raise SchemaHallucinationException(
                                f"Relationship ':{rt}' cannot connect (:{left_lbl})->(:{right_lbl}).",
                                details={
                                    "subtype": "incompatible_endpoints",
                                    "rel_type": rt,
                                    "src_label": left_lbl,
                                    "tgt_label": right_lbl,
                                    "direction": rp.direction,
                                },
                            )
                    elif rp.direction == "IN":
                        in_ok = any(
                            (right_lbl is None or s.source_label == right_lbl)
                            and (left_lbl is None or s.target_label == left_lbl)
                            for s in specs
                        )
                        if not in_ok:
                            rev_ok = any(
                                (left_lbl is None or s.source_label == left_lbl)
                                and (right_lbl is None or s.target_label == right_lbl)
                                for s in specs
                            )
                            if rev_ok:
                                raise SchemaHallucinationException(
                                    f"Inverted direction for ':{rt}': schema forbids (:{left_lbl})<-[:{rt}]-(:{right_lbl}); expected (:{left_lbl})-[:{rt}]->(:{right_lbl}).",
                                    details={
                                        "subtype": "inverted_direction",
                                        "rel_type": rt,
                                        "src_label": left_lbl,
                                        "tgt_label": right_lbl,
                                        "direction": rp.direction,
                                        "expected_direction": "OUT",
                                    },
                                )
                            raise SchemaHallucinationException(
                                f"Relationship ':{rt}' cannot connect (:{left_lbl})<-(:{right_lbl}).",
                                details={
                                    "subtype": "incompatible_endpoints",
                                    "rel_type": rt,
                                    "src_label": left_lbl,
                                    "tgt_label": right_lbl,
                                    "direction": rp.direction,
                                },
                            )
                    else:  # BOTH
                        both_ok = any(
                            (
                                (left_lbl is None or s.source_label == left_lbl)
                                and (right_lbl is None or s.target_label == right_lbl)
                            )
                            or (
                                (right_lbl is None or s.source_label == right_lbl)
                                and (left_lbl is None or s.target_label == left_lbl)
                            )
                            for s in specs
                        )
                        if not both_ok:
                            raise SchemaHallucinationException(
                                f"Relationship ':{rt}' cannot connect (:{left_lbl}) and (:{right_lbl}).",
                                details={
                                    "subtype": "incompatible_endpoints",
                                    "rel_type": rt,
                                    "src_label": left_lbl,
                                    "tgt_label": right_lbl,
                                    "direction": rp.direction,
                                },
                            )

                if rp.var:
                    if rp.var in var_node_labels:
                        raise SchemaHallucinationException(
                            f"Variable '{rp.var}' used for both node and relationship.",
                            details={"subtype": "variable_conflict", "var": rp.var},
                        )
                    var_rel_types[rp.var] = list(rp.rel_types)

                if rp.rel_types and rp.properties:
                    allowed_rel_props: set[str] = set()
                    for rt in rp.rel_types:
                        allowed_rel_props.update(self.schema.rel_properties(rt))
                    for prop in rp.properties:
                        if prop not in allowed_rel_props:
                            raise SchemaHallucinationException(
                                f"Unknown relationship property '{prop}' on ':{'|'.join(rp.rel_types)}'.",
                                details={
                                    "subtype": "unknown_property",
                                    "owner_type": "relationship",
                                    "label": "|".join(rp.rel_types),
                                    "property": prop,
                                    "var": rp.var,
                                    "inline": True,
                                },
                            )

        # Infer missing node labels when uniquely constrained by connected typed relationships
        for pat in ast.patterns:
            for idx, rp in enumerate(pat.rels):
                if len(rp.rel_types) == 1:
                    specs = self.schema.find_rel_specs(rp.rel_types[0])
                    if len(specs) == 1:
                        spec = specs[0]
                        ln = pat.nodes[idx]
                        rn = pat.nodes[idx + 1]
                        if rp.direction == "OUT":
                            if ln.var and var_node_labels.get(ln.var) is None:
                                var_node_labels[ln.var] = spec.source_label
                            if rn.var and var_node_labels.get(rn.var) is None:
                                var_node_labels[rn.var] = spec.target_label
                        elif rp.direction == "IN":
                            if ln.var and var_node_labels.get(ln.var) is None:
                                var_node_labels[ln.var] = spec.target_label
                            if rn.var and var_node_labels.get(rn.var) is None:
                                var_node_labels[rn.var] = spec.source_label

        # Pass 3: Validate expressions in WHERE, RETURN, and ORDER BY
        return_aliases = {item.alias for item in ast.return_items if item.alias}

        def validate_expr(expr: Expr | None, allow_alias: bool = False) -> None:
            if expr is None:
                return
            if isinstance(expr, VarExpr):
                if allow_alias and expr.name in return_aliases:
                    return
                if expr.name not in var_node_labels and expr.name not in var_rel_types:
                    raise SchemaHallucinationException(
                        f"Undefined variable '{expr.name}'.",
                        details={"subtype": "undefined_variable", "var": expr.name},
                    )
            elif isinstance(expr, PropExpr):
                if expr.var in var_node_labels:
                    lbl = var_node_labels[expr.var]
                    if lbl is not None and expr.prop not in self.schema.node_properties(lbl):
                        raise SchemaHallucinationException(
                            f"Unknown property '{expr.prop}' on variable '{expr.var}' (:{lbl}).",
                            details={
                                "subtype": "unknown_property",
                                "owner_type": "node",
                                "label": lbl,
                                "property": expr.prop,
                                "var": expr.var,
                                "inline": False,
                            },
                        )
                    if lbl is None:
                        all_node_props = set().union(
                            *(self.schema.node_properties(l) for l in self.schema.all_labels())
                        )
                        if expr.prop not in all_node_props:
                            raise SchemaHallucinationException(
                                f"Unknown property '{expr.prop}' on unlabeled variable '{expr.var}'.",
                                details={
                                    "subtype": "unknown_property",
                                    "owner_type": "node",
                                    "label": None,
                                    "property": expr.prop,
                                    "var": expr.var,
                                    "inline": False,
                                },
                            )
                elif expr.var in var_rel_types:
                    rts = var_rel_types[expr.var]
                    if rts:
                        allowed = set().union(*(self.schema.rel_properties(rt) for rt in rts))
                        if expr.prop not in allowed:
                            raise SchemaHallucinationException(
                                f"Unknown relationship property '{expr.prop}' on '{expr.var}' (:{'|'.join(rts)}).",
                                details={
                                    "subtype": "unknown_property",
                                    "owner_type": "relationship",
                                    "label": "|".join(rts),
                                    "property": expr.prop,
                                    "var": expr.var,
                                    "inline": False,
                                },
                            )
                else:
                    raise SchemaHallucinationException(
                        f"Undefined variable '{expr.var}' in '{expr.var}.{expr.prop}'.",
                        details={"subtype": "undefined_variable", "var": expr.var},
                    )
            elif isinstance(expr, FuncExpr):
                validate_expr(expr.arg, allow_alias=False)
            elif isinstance(expr, UnaryExpr):
                validate_expr(expr.operand, allow_alias=allow_alias)
            elif isinstance(expr, BinaryExpr):
                validate_expr(expr.left, allow_alias=allow_alias)
                validate_expr(expr.right, allow_alias=allow_alias)
            elif isinstance(expr, ListExpr):
                for item in expr.items:
                    validate_expr(item, allow_alias=False)

        validate_expr(ast.where, allow_alias=False)
        for item in ast.return_items:
            validate_expr(item.expr, allow_alias=False)
        for order_item in ast.order_by:
            validate_expr(order_item.expr, allow_alias=True)

        return var_node_labels, var_rel_types

    # ----------------------------- Pattern Matching -----------------------------

    def _match_all_patterns(self, patterns: list[PathPattern]) -> list[dict[str, Any]]:
        current_bindings: list[dict[str, Any]] = [{}]
        for pat in patterns:
            next_bindings: list[dict[str, Any]] = []
            for base in current_bindings:
                next_bindings.extend(self._match_path(pat, base))
            current_bindings = next_bindings
        return current_bindings

    def _match_path(
        self, pat: PathPattern, initial_binding: dict[str, Any]
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        used_edges: set[str] = set()

        def node_matches(node: GraphNode, spec: NodePattern, env: dict[str, Any]) -> bool:
            if spec.label and node.label != spec.label:
                return False
            for k, v in spec.properties.items():
                if node.properties.get(k) != v:
                    return False
            if spec.var and spec.var in env:
                bound = env[spec.var]
                if not isinstance(bound, GraphNode) or bound.node_id != node.node_id:
                    return False
            return True

        def edge_matches_props(edge: GraphEdge, rp: RelPattern) -> bool:
            if rp.rel_types and edge.rel_type not in rp.rel_types:
                return False
            for k, v in rp.properties.items():
                if edge.properties.get(k) != v:
                    return False
            return True

        def iter_candidate_nodes(spec: NodePattern, env: dict[str, Any]) -> list[GraphNode]:
            if spec.var and spec.var in env:
                bound = env[spec.var]
                return [bound] if isinstance(bound, GraphNode) and node_matches(bound, spec, env) else []
            if spec.label:
                ids = self._nodes_by_label.get(spec.label, [])
                candidates = [self._nodes[nid] for nid in ids]
            else:
                candidates = list(self._nodes.values())
            return [n for n in candidates if node_matches(n, spec, env)]

        def step_edges(
            cur_node: GraphNode, rp: RelPattern, env: dict[str, Any]
        ) -> list[tuple[GraphEdge, GraphNode]]:
            out_pairs: list[tuple[GraphEdge, GraphNode]] = []
            if rp.direction in ("OUT", "BOTH"):
                for _, nbr_id, _, data in self.graph.out_edges(cur_node.node_id, keys=True, data=True):
                    edge: GraphEdge = data["edge_obj"]
                    if edge.edge_id in used_edges:
                        continue
                    if edge_matches_props(edge, rp):
                        if rp.var and rp.var in env:
                            bound = env[rp.var]
                            if not isinstance(bound, GraphEdge) or bound.edge_id != edge.edge_id:
                                continue
                        out_pairs.append((edge, self._nodes[nbr_id]))
            if rp.direction in ("IN", "BOTH"):
                for src_id, _, _, data in self.graph.in_edges(cur_node.node_id, keys=True, data=True):
                    edge = data["edge_obj"]
                    if edge.edge_id in used_edges:
                        continue
                    if edge_matches_props(edge, rp):
                        if rp.var and rp.var in env:
                            bound = env[rp.var]
                            if not isinstance(bound, GraphEdge) or bound.edge_id != edge.edge_id:
                                continue
                        out_pairs.append((edge, self._nodes[src_id]))
            return out_pairs

        def walk_var_hops(
            rel_idx: int,
            cur_node: GraphNode,
            rp: RelPattern,
            depth: int,
            env: dict[str, Any],
        ) -> None:
            if depth >= rp.min_hops:
                next_spec = pat.nodes[rel_idx + 1]
                if node_matches(cur_node, next_spec, env):
                    next_env = dict(env)
                    if next_spec.var:
                        next_env[next_spec.var] = cur_node
                    dfs_rel(rel_idx + 1, cur_node, next_env)
            if depth >= rp.max_hops:
                return
            for edge, nxt_node in step_edges(cur_node, rp, env):
                used_edges.add(edge.edge_id)
                next_env = dict(env)
                if rp.var and rp.max_hops == 1:
                    next_env[rp.var] = edge
                walk_var_hops(rel_idx, nxt_node, rp, depth + 1, next_env)
                used_edges.remove(edge.edge_id)

        def dfs_rel(rel_idx: int, cur_node: GraphNode, env: dict[str, Any]) -> None:
            if rel_idx == len(pat.rels):
                results.append(env)
                return
            rp = pat.rels[rel_idx]
            walk_var_hops(rel_idx, cur_node, rp, 0, env)

        start_spec = pat.nodes[0]
        for start_node in iter_candidate_nodes(start_spec, initial_binding):
            env0 = dict(initial_binding)
            if start_spec.var:
                env0[start_spec.var] = start_node
            dfs_rel(0, start_node, env0)

        return results

    # ----------------------------- Expression & Return Eval -----------------------------

    def _eval_expr(self, expr: Expr, env: dict[str, Any]) -> Any:
        if isinstance(expr, LiteralExpr):
            return expr.value
        if isinstance(expr, ListExpr):
            return [self._eval_expr(x, env) for x in expr.items]
        if isinstance(expr, VarExpr):
            obj = env.get(expr.name)
            if isinstance(obj, GraphNode):
                return {"_id": obj.node_id, "_label": obj.label, **obj.properties}
            if isinstance(obj, GraphEdge):
                return {"_id": obj.edge_id, "_type": obj.rel_type, **obj.properties}
            return obj
        if isinstance(expr, PropExpr):
            obj = env.get(expr.var)
            if isinstance(obj, (GraphNode, GraphEdge)):
                return obj.properties.get(expr.prop)
            if isinstance(obj, dict):
                return obj.get(expr.prop)
            return None
        if isinstance(expr, UnaryExpr):
            val = self._eval_expr(expr.operand, env)
            if expr.op == "NOT":
                return not bool(val)
            if expr.op == "IS_NULL":
                return val is None
            if expr.op == "IS_NOT_NULL":
                return val is not None
            return None
        if isinstance(expr, BinaryExpr):
            if expr.op == "AND":
                return bool(self._eval_expr(expr.left, env)) and bool(
                    self._eval_expr(expr.right, env)
                )
            if expr.op == "OR":
                return bool(self._eval_expr(expr.left, env)) or bool(
                    self._eval_expr(expr.right, env)
                )
            lv = self._eval_expr(expr.left, env)
            rv = self._eval_expr(expr.right, env)
            if expr.op == "=":
                return lv == rv
            if expr.op == "<>":
                return lv != rv
            if expr.op in ("<", ">", "<=", ">="):
                if lv is None or rv is None:
                    return False
                if expr.op == "<":
                    return lv < rv
                if expr.op == ">":
                    return lv > rv
                if expr.op == "<=":
                    return lv <= rv
                return lv >= rv
            if expr.op == "IN":
                return lv in (rv or [])
            if expr.op == "CONTAINS":
                return isinstance(lv, str) and isinstance(rv, str) and (rv in lv)
            if expr.op == "STARTS_WITH":
                return isinstance(lv, str) and isinstance(rv, str) and lv.startswith(rv)
            if expr.op == "ENDS_WITH":
                return isinstance(lv, str) and isinstance(rv, str) and lv.endswith(rv)
        return None

    def _eval_bool(self, expr: Expr, env: dict[str, Any]) -> bool:
        return bool(self._eval_expr(expr, env))

    @staticmethod
    def _contains_agg(expr: Expr) -> bool:
        if isinstance(expr, FuncExpr):
            return True
        if isinstance(expr, UnaryExpr):
            return EmbeddedCypherEngine._contains_agg(expr.operand)
        if isinstance(expr, BinaryExpr):
            return EmbeddedCypherEngine._contains_agg(expr.left) or EmbeddedCypherEngine._contains_agg(
                expr.right
            )
        return False

    @staticmethod
    def _freeze(val: Any) -> Any:
        if isinstance(val, dict):
            return tuple((k, EmbeddedCypherEngine._freeze(val[k])) for k in sorted(val.keys()))
        if isinstance(val, list):
            return tuple(EmbeddedCypherEngine._freeze(x) for x in val)
        return val

    def _eval_agg(self, func: FuncExpr, group_envs: list[dict[str, Any]]) -> Any:
        if func.name == "COUNT":
            if func.arg is None:
                return len(group_envs)
            vals = [self._eval_expr(func.arg, env) for env in group_envs]
            vals = [v for v in vals if v is not None]
            if func.distinct:
                seen: set[Any] = set()
                uniq = []
                for v in vals:
                    fv = self._freeze(v)
                    if fv not in seen:
                        seen.add(fv)
                        uniq.append(v)
                return len(uniq)
            return len(vals)

        assert func.arg is not None
        vals = [self._eval_expr(func.arg, env) for env in group_envs]
        vals = [v for v in vals if v is not None]
        if func.distinct:
            seen_d: set[Any] = set()
            dedup = []
            for v in vals:
                fv = self._freeze(v)
                if fv not in seen_d:
                    seen_d.add(fv)
                    dedup.append(v)
            vals = dedup

        if func.name == "COLLECT":
            return vals
        if not vals:
            return None
        if func.name == "SUM":
            return round(sum(vals), 6) if any(isinstance(v, float) for v in vals) else sum(vals)
        if func.name == "AVG":
            return round(float(statistics.mean(vals)), 4)
        if func.name == "MIN":
            return min(vals)
        if func.name == "MAX":
            return max(vals)
        return None

    def _evaluate_return(
        self,
        ast: CypherQueryAST,
        bindings: list[dict[str, Any]],
        var_node_labels: dict[str, str | None],
        var_rel_types: dict[str, list[str]],
    ) -> tuple[list[str], list[dict[str, Any]]]:
        del var_node_labels, var_rel_types
        columns = [item.alias or item.raw_label for item in ast.return_items]
        has_agg = any(self._contains_agg(item.expr) for item in ast.return_items)

        rows_with_env: list[tuple[dict[str, Any], dict[str, Any]]] = []
        if not has_agg:
            for env in bindings:
                row = {
                    col: self._eval_expr(item.expr, env)
                    for col, item in zip(columns, ast.return_items)
                }
                rows_with_env.append((row, env))
        else:
            key_indices = [
                i for i, item in enumerate(ast.return_items) if not self._contains_agg(item.expr)
            ]
            if not key_indices:
                # Ungrouped aggregate (e.g., RETURN COUNT(p))
                if not bindings and all(
                    isinstance(item.expr, FuncExpr) and item.expr.name == "COUNT"
                    for item in ast.return_items
                ):
                    row = {col: 0 for col in columns}
                    rows_with_env.append((row, {}))
                elif bindings:
                    row = {
                        col: (
                            self._eval_agg(item.expr, bindings)
                            if isinstance(item.expr, FuncExpr)
                            else self._eval_expr(item.expr, bindings[0])
                        )
                        for col, item in zip(columns, ast.return_items)
                    }
                    rows_with_env.append((row, bindings[0]))
            else:
                groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
                group_order: list[tuple[Any, ...]] = []
                group_raw_keys: dict[tuple[Any, ...], list[Any]] = {}
                for env in bindings:
                    raw_keys = [self._eval_expr(ast.return_items[i].expr, env) for i in key_indices]
                    frozen_key = tuple(self._freeze(k) for k in raw_keys)
                    if frozen_key not in groups:
                        groups[frozen_key] = []
                        group_order.append(frozen_key)
                        group_raw_keys[frozen_key] = raw_keys
                    groups[frozen_key].append(env)

                for fk in group_order:
                    grp_envs = groups[fk]
                    raw_keys = group_raw_keys[fk]
                    row = {}
                    key_pos = 0
                    for idx, (col, item) in enumerate(zip(columns, ast.return_items)):
                        if idx in key_indices:
                            row[col] = raw_keys[key_pos]
                            key_pos += 1
                        elif isinstance(item.expr, FuncExpr):
                            row[col] = self._eval_agg(item.expr, grp_envs)
                        else:
                            row[col] = self._eval_expr(item.expr, grp_envs[0])
                    rows_with_env.append((row, grp_envs[0]))

        if ast.distinct:
            deduped: list[tuple[dict[str, Any], dict[str, Any]]] = []
            seen: set[Any] = set()
            for row, env in rows_with_env:
                key = self._freeze(row)
                if key not in seen:
                    seen.add(key)
                    deduped.append((row, env))
            rows_with_env = deduped

        if ast.order_by:
            # Sort sequentially in reverse order of keys (Python Timsort is stable)
            for order_item in reversed(ast.order_by):
                def sort_key(pair: tuple[dict[str, Any], dict[str, Any]], oi=order_item) -> tuple[bool, Any]:
                    row, env = pair
                    if isinstance(oi.expr, VarExpr) and oi.expr.name in row:
                        val = row[oi.expr.name]
                    else:
                        raw_str = format_expr(oi.expr)
                        if raw_str in row:
                            val = row[raw_str]
                        else:
                            val = self._eval_expr(oi.expr, env)
                    return (val is None, "" if val is None else val)

                rows_with_env.sort(key=sort_key, reverse=order_item.descending)

        records = [row for row, _ in rows_with_env]
        if ast.limit is not None:
            records = records[: ast.limit]

        return columns, records
