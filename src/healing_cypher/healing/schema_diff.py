"""Schema-aware Graph Diff Analyzer for Cypher syntax, schema hallucination, and empty-result errors."""

from __future__ import annotations

import difflib
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from healing_cypher.cypher.base import ExecutionResult
from healing_cypher.cypher.parser import (
    BinaryExpr,
    CypherQueryAST,
    CypherSyntaxException,
    Expr,
    FuncExpr,
    ListExpr,
    LiteralExpr,
    PropExpr,
    UnaryExpr,
    parse_cypher,
)
from healing_cypher.cypher.schema import GraphSchema, RelationshipSpec


class RepairSuggestion(BaseModel):
    """Concrete, actionable repair instruction grounded in the target GraphSchema."""

    kind: Literal[
        "syntax",
        "replace_label",
        "replace_rel",
        "flip_direction",
        "replace_property",
        "bind_rel_var",
        "relocate_property",
        "relocate_entity_filter",
        "fix_entity_literal",
        "soften_match",
    ]
    target: str
    replacement: str
    confidence: float = 0.8
    rationale: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class SchemaDiffReport(BaseModel):
    """Structured diagnostic comparing a failed Cypher query against the live GraphSchema."""

    error_category: Literal[
        "none",
        "syntax",
        "schema_label",
        "schema_rel",
        "schema_direction",
        "schema_property",
        "schema_var",
        "empty_result",
    ]
    blocking_issue: str
    suggestions: list[RepairSuggestion] = Field(default_factory=list)
    feedback_prompt_block: str = ""


# Common lexical semantic priors across knowledge graphs (domain-agnostic priors, not gold labels)
_REL_SYNONYM_PRIORS: dict[str, list[str]] = {
    "WROTE": ["AUTHORED"],
    "WRITTEN_BY": ["AUTHORED"],
    "PUBLISHED_IN": ["APPEARS_IN"],
    "PUBLISHED_AT": ["APPEARS_IN"],
    "HAS_TOPIC": ["COVERS"],
    "ABOUT": ["COVERS"],
    "SPONSORED_BY": ["FUNDED_BY"],
    "SUPPORTED_BY": ["FUNDED_BY"],
    "WORKS_ON": ["ASSIGNED_TO"],
    "WORKS_FOR": ["BELONGS_TO", "DELIVERS_FOR"],
    "IN_DEPARTMENT": ["BELONGS_TO"],
    "MEMBER_OF": ["BELONGS_TO"],
    "MANAGES": ["REPORTS_TO"],
    "FOR_CLIENT": ["DELIVERS_FOR"],
    "HAS_SKILL": ["CERTIFIED_IN"],
    "SKILLED_IN": ["CERTIFIED_IN"],
    "TREATS": ["INDICATED_FOR"],
    "TARGETS": ["TARGETS_GENE"],
    "BINDS": ["TARGETS_GENE"],
    "INHIBITS": ["TARGETS_GENE"],
    "CAUSES": ["ASSOCIATED_WITH_DISEASE"],
    "LINKED_TO": ["ASSOCIATED_WITH_DISEASE"],
    "IN_PATHWAY": ["PARTICIPATES_IN"],
    "TESTS": ["EVALUATES"],
    "EVALUATED_IN": ["EVALUATES"],
}

_LABEL_SYNONYM_PRIORS: dict[str, list[str]] = {
    "Researcher": ["Author"],
    "Writer": ["Author"],
    "Scientist": ["Author"],
    "Article": ["Paper"],
    "Publication": ["Paper"],
    "Conference": ["Venue"],
    "Journal": ["Venue"],
    "Funding": ["Grant"],
    "Worker": ["Employee"],
    "Staff": ["Employee"],
    "Manager": ["Employee"],
    "Team": ["Department"],
    "Dept": ["Department"],
    "Customer": ["Client"],
    "Drug": ["Compound"],
    "Medication": ["Compound"],
    "Trial": ["ClinicalTrial"],
    "Study": ["ClinicalTrial"],
    "Condition": ["Disease"],
}

_PROP_SYNONYM_PRIORS: dict[str, list[str]] = {
    "citation_count": ["citations"],
    "num_citations": ["citations"],
    "cited_by": ["citations"],
    "hindex": ["h_index"],
    "paper_title": ["title"],
    "name": ["title", "symbol", "nct_id", "code"],
    "title": ["name"],
    "symbol": ["name"],
    "gene_name": ["symbol"],
    "trial_id": ["nct_id"],
    "grant_id": ["code"],
    "salary": ["salary_k"],
    "tenure": ["tenure_years"],
    "budget": ["budget_k", "budget_m"],
    "contract_value": ["contract_value_k"],
    "allocation": ["allocation_pct"],
    "affinity": ["affinity_nm"],
    "mw": ["molecular_weight"],
    "status": ["approval_status", "status"],
    "prevalence": ["prevalence_per_100k"],
}


class SchemaDiffAnalyzer:
    """Computes exact Graph Schema Diffs from Cypher execution failures."""

    def analyze(
        self,
        query: str,
        result: ExecutionResult,
        schema: GraphSchema,
        entity_values: dict[str, dict[str, list[Any]]] | None = None,
    ) -> SchemaDiffReport:
        if result.success and result.matched_bindings > 0:
            return SchemaDiffReport(
                error_category="none",
                blocking_issue="Query succeeded.",
                suggestions=[],
                feedback_prompt_block="",
            )

        err_type = result.error_type
        if err_type == "CypherSyntaxError":
            return self._analyze_syntax(query, result, schema)
        if err_type == "SchemaHallucinationError":
            return self._analyze_schema_hallucination(query, result, schema)
        if err_type == "EmptyResult" or result.matched_bindings == 0:
            return self._analyze_empty_result(query, schema, entity_values)

        return SchemaDiffReport(
            error_category="syntax",
            blocking_issue=result.error_message or "Execution error.",
            suggestions=[],
            feedback_prompt_block=self._format_prompt(
                "ExecutionError", result.error_message, [], schema
            ),
        )

    # ----------------------------- Syntax Diff -----------------------------

    def _analyze_syntax(
        self, query: str, result: ExecutionResult, schema: GraphSchema
    ) -> SchemaDiffReport:
        suggestions: list[RepairSuggestion] = []
        subtype = result.error_details.get("subtype", "")

        if "```" in query:
            cleaned = re.sub(r"```(?:cypher)?\s*", "", query).replace("```", "").strip()
            suggestions.append(
                RepairSuggestion(
                    kind="syntax",
                    target=query,
                    replacement=cleaned,
                    confidence=0.98,
                    rationale="Remove markdown code fences around Cypher query.",
                )
            )

        if "==" in query:
            suggestions.append(
                RepairSuggestion(
                    kind="syntax",
                    target="==",
                    replacement="=",
                    confidence=0.99,
                    rationale="Replace SQL equality '==' with Cypher '='.",
                )
            )

        if "!=" in query:
            suggestions.append(
                RepairSuggestion(
                    kind="syntax",
                    target="!=",
                    replacement="<>",
                    confidence=0.99,
                    rationale="Replace '!=' with Cypher inequality '<>'.",
                )
            )

        # Missing colon before uppercase relationship name: -[AUTHORED]-> or <-[AUTHORED]-
        missing_colon = re.finditer(r"-\[([A-Z][A-Z0-9_]*)\]", query)
        for m in missing_colon:
            rt = m.group(1)
            suggestions.append(
                RepairSuggestion(
                    kind="syntax",
                    target=m.group(0),
                    replacement=f"-[:{rt}]",
                    confidence=0.96,
                    rationale=f"Add missing ':' before relationship type '{rt}'.",
                )
            )

        # Malformed bracket arrows like -[:REL> or [:REL]->
        malformed_out = re.finditer(r"-\[(:?[A-Za-z0-9_|\s:]+)\](?!->|-)", query)
        for m in malformed_out:
            inner = m.group(1).strip()
            if not inner.startswith(":"):
                inner = f":{inner}"
            # If followed immediately by '>'
            after = query[m.end() : m.end() + 1]
            if after == ">":
                suggestions.append(
                    RepairSuggestion(
                        kind="syntax",
                        target=query[m.start() : m.end() + 1],
                        replacement=f"-[{inner}]->",
                        confidence=0.92,
                        rationale="Fix malformed outgoing relationship arrow ']->'.",
                    )
                )

        # GROUP BY leakage
        gb = re.search(r"\bGROUP\s+BY\b.+?(?=\bORDER\b|\bLIMIT\b|$)", query, flags=re.IGNORECASE)
        if gb:
            suggestions.append(
                RepairSuggestion(
                    kind="syntax",
                    target=gb.group(0),
                    replacement="",
                    confidence=0.90,
                    rationale="Remove invalid SQL 'GROUP BY'; Cypher groups implicitly in RETURN.",
                )
            )

        # Unbalanced parentheses or brackets
        open_p, close_p = query.count("("), query.count(")")
        if open_p > close_p:
            # Usually missing ')' right before RETURN, WHERE, or '-'
            patched = re.sub(
                r"(\([^\(\)]+?)(?=\s+(?:WHERE|RETURN|ORDER|LIMIT)\b|\s*-)",
                r"\1)",
                query,
                count=open_p - close_p,
            )
            if patched == query:
                patched = query + (")" * (open_p - close_p))
            suggestions.append(
                RepairSuggestion(
                    kind="syntax",
                    target=query,
                    replacement=patched,
                    confidence=0.85,
                    rationale="Close unclosed '(' in Cypher pattern.",
                )
            )
        elif close_p > open_p:
            # Trim extra ')'
            patched = query
            for _ in range(close_p - open_p):
                idx = patched.rfind(")")
                if idx != -1:
                    patched = patched[:idx] + patched[idx + 1 :]
            suggestions.append(
                RepairSuggestion(
                    kind="syntax",
                    target=query,
                    replacement=patched,
                    confidence=0.82,
                    rationale="Remove stray unmatched ')'.",
                )
            )

        open_b, close_b = query.count("["), query.count("]")
        if open_b > close_b:
            patched = re.sub(r"(-\[[^\[\]]+?)(?=->|-)", r"\1]", query, count=open_b - close_b)
            suggestions.append(
                RepairSuggestion(
                    kind="syntax",
                    target=query,
                    replacement=patched,
                    confidence=0.84,
                    rationale="Close unclosed '[' in relationship pattern.",
                )
            )

        # Unclosed single quote
        if subtype == "unclosed_string" or (query.count("'") % 2 == 1):
            patched = re.sub(r"('[^'\n]*?)(?=\s+(?:RETURN|WHERE|AND|OR|ORDER|LIMIT)\b|$)", r"\1'", query, count=1)
            suggestions.append(
                RepairSuggestion(
                    kind="syntax",
                    target=query,
                    replacement=patched,
                    confidence=0.82,
                    rationale="Close unclosed string literal quote.",
                )
            )

        # Missing RETURN fallback if query only has MATCH
        if subtype == "missing_return" and "RETURN" not in query.upper():
            vars_found = re.findall(r"\(([a-zA-Z_][a-zA-Z0-9_]*)\s*(?::|\))", query)
            ret_var = vars_found[-1] if vars_found else "*"
            suggestions.append(
                RepairSuggestion(
                    kind="syntax",
                    target=query,
                    replacement=f"{query.strip()} RETURN {ret_var}",
                    confidence=0.70,
                    rationale=f"Append missing RETURN clause for matched variable '{ret_var}'.",
                )
            )

        return SchemaDiffReport(
            error_category="syntax",
            blocking_issue=result.error_message,
            suggestions=suggestions,
            feedback_prompt_block=self._format_prompt(
                "CypherSyntaxError", result.error_message, suggestions, schema
            ),
        )

    # ----------------------------- Schema Diff -----------------------------

    def _analyze_schema_hallucination(
        self, query: str, result: ExecutionResult, schema: GraphSchema
    ) -> SchemaDiffReport:
        details = dict(result.error_details)
        subtype = details.get("subtype", "")

        # If error came from LiveNeo4jBackend without rich error_details, infer subtype from AST
        if not subtype:
            subtype, details = self._infer_schema_diff_from_ast(query, schema, result.error_message)

        suggestions: list[RepairSuggestion] = []
        cat: Literal[
            "schema_label",
            "schema_rel",
            "schema_direction",
            "schema_property",
            "schema_var",
        ] = "schema_rel"

        if subtype == "unknown_label":
            cat = "schema_label"
            bad_lbl = details.get("label", "")
            inline_props = set(details.get("inline_props", []))
            var_name = details.get("var")
            best_lbl = self._suggest_best_label(bad_lbl, inline_props, var_name, query, schema)
            if best_lbl:
                suggestions.append(
                    RepairSuggestion(
                        kind="replace_label",
                        target=f":{bad_lbl}",
                        replacement=f":{best_lbl}",
                        confidence=0.92,
                        rationale=(
                            f"Label ':{bad_lbl}' is not in {schema.domain}. "
                            f"Closest valid label is ':{best_lbl}' with properties "
                            f"{sorted(schema.node_properties(best_lbl))}."
                        ),
                        metadata={"bad_label": bad_lbl, "good_label": best_lbl},
                    )
                )

        elif subtype == "inverted_direction":
            cat = "schema_direction"
            rt = details.get("rel_type", "")
            src_lbl = details.get("src_label")
            tgt_lbl = details.get("tgt_label")
            cur_dir = details.get("direction", "OUT")
            exp_dir = details.get("expected_direction", "IN" if cur_dir == "OUT" else "OUT")
            suggestions.append(
                RepairSuggestion(
                    kind="flip_direction",
                    target=rt,
                    replacement=rt,
                    confidence=0.97,
                    rationale=(
                        f"Inverted edge direction for ':{rt}'. Schema enforces "
                        f"{self._describe_rel_specs(rt, schema)} (flip arrow to {exp_dir})."
                    ),
                    metadata={
                        "rel_type": rt,
                        "src_label": src_lbl,
                        "tgt_label": tgt_lbl,
                        "current_direction": cur_dir,
                        "expected_direction": exp_dir,
                    },
                )
            )

        elif subtype in ("unknown_relationship", "incompatible_endpoints"):
            cat = "schema_rel"
            rt = details.get("rel_type", "")
            src_lbl = details.get("src_label")
            tgt_lbl = details.get("tgt_label")
            cur_dir = details.get("direction", "OUT")
            best_spec, need_flip = self._suggest_best_relationship(
                rt, src_lbl, tgt_lbl, cur_dir, schema
            )
            if best_spec is not None:
                suggestions.append(
                    RepairSuggestion(
                        kind="replace_rel",
                        target=rt,
                        replacement=best_spec.rel_type,
                        confidence=0.93,
                        rationale=(
                            f"Replace invalid relationship ':{rt}' with valid schema edge "
                            f"(:{best_spec.source_label})-[:{best_spec.rel_type}]->(:{best_spec.target_label})."
                        ),
                        metadata={
                            "bad_rel": rt,
                            "good_rel": best_spec.rel_type,
                            "src_label": src_lbl,
                            "tgt_label": tgt_lbl,
                            "flip_direction": need_flip,
                            "spec_source": best_spec.source_label,
                            "spec_target": best_spec.target_label,
                        },
                    )
                )

        elif subtype == "unknown_property":
            cat = "schema_property"
            bad_prop = details.get("property", "")
            label = details.get("label")
            owner_type = details.get("owner_type", "node")
            var_name = details.get("var")
            is_inline = bool(details.get("inline", False))

            # Check if another bound node variable in MATCH owns this property (cross-node relocation)
            if owner_type == "node":
                reloc_sugg = self._try_relocate_property(
                    query, bad_prop, label, var_name, is_inline, schema
                )
                if reloc_sugg is not None:
                    suggestions.append(reloc_sugg)

            if not suggestions:
                if owner_type == "node" and label:
                    candidates = sorted(schema.node_properties(label))
                elif owner_type == "relationship" and label:
                    candidates = sorted(
                        set().union(*(schema.rel_properties(r) for r in label.split("|")))
                    )
                else:
                    candidates = sorted(
                        set().union(*(schema.node_properties(l) for l in schema.all_labels()))
                    )

                best_prop = self._suggest_best_property(bad_prop, candidates)
                if best_prop:
                    suggestions.append(
                        RepairSuggestion(
                            kind="replace_property",
                            target=bad_prop,
                            replacement=best_prop,
                            confidence=0.91,
                            rationale=(
                                f"Property '{bad_prop}' does not exist on {owner_type} '{label}'. "
                                f"Closest valid property is '{best_prop}' (valid: {candidates})."
                            ),
                            metadata={
                                "var": var_name,
                                "label": label,
                                "bad_prop": bad_prop,
                                "good_prop": best_prop,
                                "inline": is_inline,
                            },
                        )
                    )

        elif subtype == "undefined_variable":
            cat = "schema_var"
            bad_var = details.get("var", "")
            try:
                ast = parse_cypher(query)
                node_var_labels: dict[str, str | None] = {}
                filtered_vars: set[str] = set()
                unbound_rels: list[str] = []
                for pat in ast.patterns:
                    for np in pat.nodes:
                        if np.var:
                            node_var_labels[np.var] = np.label or node_var_labels.get(np.var)
                            if np.properties:
                                filtered_vars.add(np.var)
                    for rp in pat.rels:
                        if rp.var is None and len(rp.rel_types) == 1:
                            unbound_rels.append(rp.rel_types[0])

                matched_vars = list(node_var_labels.keys())
                prop_m = re.search(rf"\b{re.escape(bad_var)}\.([A-Za-z_][A-Za-z0-9_]*)\b", query)

                # 1. Check if bad_var.prop matches an unbound relationship's property in MATCH
                if prop_m and unbound_rels:
                    req_prop = prop_m.group(1)
                    matching_rts = [
                        rt for rt in unbound_rels if req_prop in schema.rel_properties(rt)
                    ]
                    if matching_rts:
                        rt = matching_rts[0]
                        suggestions.append(
                            RepairSuggestion(
                                kind="bind_rel_var",
                                target=f":{rt}",
                                replacement=f"{bad_var}:{rt}",
                                confidence=0.93,
                                rationale=f"Bind relationship variable '{bad_var}' to ':{rt}' which defines property '{req_prop}'.",
                                metadata={"var": bad_var, "rel_type": rt, "prop": req_prop},
                            )
                        )

                # 2. Otherwise match against bound node variables
                if not suggestions and prop_m and matched_vars:
                    req_prop = prop_m.group(1)
                    compatible = [
                        v
                        for v in matched_vars
                        if node_var_labels.get(v)
                        and req_prop in schema.node_properties(node_var_labels[v] or "")
                    ]
                    if compatible:
                        unfiltered = [v for v in compatible if v not in filtered_vars]
                        pool = unfiltered or compatible
                        best_var = max(
                            pool,
                            key=lambda v: difflib.SequenceMatcher(None, bad_var, v).ratio(),
                        )
                        suggestions.append(
                            RepairSuggestion(
                                kind="syntax",
                                target=f"{bad_var}.",
                                replacement=f"{best_var}.",
                                confidence=0.84,
                                rationale=f"Replace undefined variable '{bad_var}' with bound variable '{best_var}'.",
                            )
                        )
                if not suggestions and prop_m and matched_vars:
                    unfiltered_all = [v for v in matched_vars if v not in filtered_vars]
                    pool_all = unfiltered_all or matched_vars
                    best_var2 = max(
                        pool_all,
                        key=lambda v: difflib.SequenceMatcher(None, bad_var, v).ratio(),
                    )
                    suggestions.append(
                        RepairSuggestion(
                            kind="syntax",
                            target=f"{bad_var}.",
                            replacement=f"{best_var2}.",
                            confidence=0.76,
                            rationale=f"Replace undefined variable '{bad_var}' with bound variable '{best_var2}'.",
                        )
                    )
            except CypherSyntaxException:
                pass

        return SchemaDiffReport(
            error_category=cat,
            blocking_issue=result.error_message,
            suggestions=suggestions,
            feedback_prompt_block=self._format_prompt(
                "SchemaHallucinationError", result.error_message, suggestions, schema
            ),
        )

    # ----------------------------- Empty Result Diff -----------------------------

    def _analyze_empty_result(
        self,
        query: str,
        schema: GraphSchema,
        entity_values: dict[str, dict[str, list[Any]]] | None,
    ) -> SchemaDiffReport:
        suggestions: list[RepairSuggestion] = []
        try:
            ast = parse_cypher(query)
        except CypherSyntaxException:
            return SchemaDiffReport(
                error_category="empty_result",
                blocking_issue="Query returned 0 rows.",
                suggestions=[],
                feedback_prompt_block=self._format_prompt(
                    "EmptyResult", "Query returned 0 rows.", [], schema
                ),
            )

        # 1. Check whether an unlabeled endpoint caused an implicit wrong direction
        var_labels: dict[str, str] = {}
        for pat in ast.patterns:
            for np in pat.nodes:
                if np.var and np.label:
                    var_labels[np.var] = np.label

        for pat in ast.patterns:
            for idx, rp in enumerate(pat.rels):
                if len(rp.rel_types) != 1:
                    continue
                specs = schema.find_rel_specs(rp.rel_types[0])
                if len(specs) != 1:
                    continue
                spec = specs[0]
                ln, rn = pat.nodes[idx], pat.nodes[idx + 1]
                l_lbl = ln.label or (var_labels.get(ln.var) if ln.var else None)
                r_lbl = rn.label or (var_labels.get(rn.var) if rn.var else None)
                if rp.direction == "OUT":
                    if (l_lbl and l_lbl != spec.source_label) or (
                        r_lbl and r_lbl != spec.target_label
                    ):
                        suggestions.append(
                            RepairSuggestion(
                                kind="flip_direction",
                                target=spec.rel_type,
                                replacement=spec.rel_type,
                                confidence=0.90,
                                rationale=f"Flip edge direction to match (:{spec.source_label})-[:{spec.rel_type}]->(:{spec.target_label}).",
                                metadata={"rel_type": spec.rel_type, "expected_direction": "IN"},
                            )
                        )
                elif rp.direction == "IN":
                    if (r_lbl and r_lbl != spec.source_label) or (
                        l_lbl and l_lbl != spec.target_label
                    ):
                        suggestions.append(
                            RepairSuggestion(
                                kind="flip_direction",
                                target=spec.rel_type,
                                replacement=spec.rel_type,
                                confidence=0.90,
                                rationale=f"Flip edge direction to match (:{spec.source_label})-[:{spec.rel_type}]->(:{spec.target_label}).",
                                metadata={"rel_type": spec.rel_type, "expected_direction": "OUT"},
                            )
                        )

        # 2. Infer labels for unlabeled variables via schema relationships so entity lookup works
        for pat in ast.patterns:
            for idx, rp in enumerate(pat.rels):
                if len(rp.rel_types) == 1:
                    specs = schema.find_rel_specs(rp.rel_types[0])
                    if len(specs) == 1:
                        sp = specs[0]
                        ln, rn = pat.nodes[idx], pat.nodes[idx + 1]
                        if rp.direction == "OUT":
                            if ln.var and ln.var not in var_labels:
                                var_labels[ln.var] = sp.source_label
                            if rn.var and rn.var not in var_labels:
                                var_labels[rn.var] = sp.target_label
                        elif rp.direction == "IN":
                            if ln.var and ln.var not in var_labels:
                                var_labels[ln.var] = sp.target_label
                            if rn.var and rn.var not in var_labels:
                                var_labels[rn.var] = sp.source_label

        # 3. Check string literals against actual graph entity values (and cross-node relocation)
        if entity_values:
            bound_nodes: list[tuple[str | None, str]] = []
            for pat in ast.patterns:
                for np in pat.nodes:
                    eff_lbl = np.label or (var_labels.get(np.var) if np.var else None)
                    if eff_lbl:
                        bound_nodes.append((np.var, eff_lbl))

            for pat in ast.patterns:
                for np in pat.nodes:
                    lbl = np.label or (var_labels.get(np.var) if np.var else None)
                    if not lbl:
                        continue
                    for prop, val in np.properties.items():
                        if isinstance(val, str):
                            sugg = self._check_entity_literal(lbl, prop, val, entity_values)
                            if sugg:
                                suggestions.append(sugg)
                            else:
                                # Check if val belongs to ANOTHER bound node label in MATCH
                                reloc = self._check_cross_node_entity(
                                    np.var, lbl, prop, val, bound_nodes, entity_values
                                )
                                if reloc:
                                    suggestions.append(reloc)

            # WHERE equality / IN comparisons
            if ast.where is not None:
                self._collect_where_literal_diffs(
                    ast.where, var_labels, entity_values, suggestions
                )

        issue = "Query matched 0 rows in the graph."
        if suggestions:
            issue += " Potential value/direction mismatches identified against graph index."
        return SchemaDiffReport(
            error_category="empty_result",
            blocking_issue=issue,
            suggestions=suggestions,
            feedback_prompt_block=self._format_prompt(
                "EmptyResult", issue, suggestions, schema
            ),
        )

    def _collect_where_literal_diffs(
        self,
        expr: Expr,
        var_labels: dict[str, str],
        entity_values: dict[str, dict[str, list[Any]]],
        out: list[RepairSuggestion],
    ) -> None:
        if isinstance(expr, BinaryExpr):
            if expr.op == "=" and isinstance(expr.left, PropExpr) and isinstance(expr.right, LiteralExpr):
                lbl = var_labels.get(expr.left.var)
                if lbl and isinstance(expr.right.value, str):
                    sugg = self._check_entity_literal(
                        lbl, expr.left.prop, expr.right.value, entity_values
                    )
                    if sugg:
                        out.append(sugg)
            elif expr.op == "IN" and isinstance(expr.left, PropExpr) and isinstance(expr.right, ListExpr):
                lbl = var_labels.get(expr.left.var)
                if lbl:
                    for item in expr.right.items:
                        if isinstance(item, LiteralExpr) and isinstance(item.value, str):
                            sugg = self._check_entity_literal(
                                lbl, expr.left.prop, item.value, entity_values
                            )
                            if sugg:
                                out.append(sugg)
            self._collect_where_literal_diffs(expr.left, var_labels, entity_values, out)
            self._collect_where_literal_diffs(expr.right, var_labels, entity_values, out)
        elif isinstance(expr, UnaryExpr):
            self._collect_where_literal_diffs(expr.operand, var_labels, entity_values, out)
        elif isinstance(expr, FuncExpr) and expr.arg is not None:
            self._collect_where_literal_diffs(expr.arg, var_labels, entity_values, out)

    @staticmethod
    def _check_entity_literal(
        label: str,
        prop: str,
        val: str,
        entity_values: dict[str, dict[str, list[Any]]],
    ) -> RepairSuggestion | None:
        candidates = [
            str(v)
            for v in entity_values.get(label, {}).get(prop, [])
            if isinstance(v, str)
        ]
        if not candidates or val in candidates:
            return None

        # Case-insensitive exact match first
        lower_map = {c.lower(): c for c in candidates}
        if val.lower() in lower_map:
            matched = lower_map[val.lower()]
            return RepairSuggestion(
                kind="fix_entity_literal",
                target=val,
                replacement=matched,
                confidence=0.96,
                rationale=f"Fix capitalization for {label}.{prop}: '{val}' -> '{matched}'.",
                metadata={"label": label, "prop": prop},
            )

        # Normalized punctuation/whitespace match
        norm = lambda s: re.sub(r"[^a-z0-9]+", "", s.lower())
        norm_map = {norm(c): c for c in candidates}
        if norm(val) in norm_map:
            matched = norm_map[norm(val)]
            return RepairSuggestion(
                kind="fix_entity_literal",
                target=val,
                replacement=matched,
                confidence=0.93,
                rationale=f"Normalize entity string for {label}.{prop}: '{val}' -> '{matched}'.",
                metadata={"label": label, "prop": prop},
            )

        # Substring containment match (e.g. 'NeurIPS 2024' or 'MAPK' -> 'MAPK Signaling')
        substr_matches = [c for c in candidates if val.lower() in c.lower()]
        if len(substr_matches) == 1:
            matched = substr_matches[0]
            return RepairSuggestion(
                kind="fix_entity_literal",
                target=val,
                replacement=matched,
                confidence=0.88,
                rationale=f"Expand partial entity name for {label}.{prop}: '{val}' -> '{matched}'.",
                metadata={"label": label, "prop": prop},
            )
        if len(substr_matches) > 1:
            return RepairSuggestion(
                kind="soften_match",
                target=val,
                replacement=val,
                confidence=0.80,
                rationale=f"Value '{val}' partially matches {len(substr_matches)} {label}.{prop} entries; switch '=' to CONTAINS.",
                metadata={"label": label, "prop": prop},
            )

        # Fuzzy difflib match
        close = difflib.get_close_matches(val, candidates, n=1, cutoff=0.55)
        if close:
            return RepairSuggestion(
                kind="fix_entity_literal",
                target=val,
                replacement=close[0],
                confidence=0.85,
                rationale=f"Closest observed {label}.{prop} value in graph: '{val}' -> '{close[0]}'.",
                metadata={"label": label, "prop": prop},
            )

        # Token-overlap fallback for truncated multi-word titles/names
        val_words = {w for w in re.findall(r"[a-z0-9]+", val.lower()) if len(w) >= 3}
        if len(val_words) >= 2:
            scored = []
            for cand in candidates:
                c_words = {w for w in re.findall(r"[a-z0-9]+", cand.lower()) if len(w) >= 3}
                overlap = len(val_words & c_words)
                if overlap >= 2 or (overlap >= 1 and overlap / len(val_words) >= 0.6):
                    scored.append((overlap / max(1, len(val_words)), overlap, cand))
            if scored:
                scored.sort(reverse=True)
                matched = scored[0][2]
                return RepairSuggestion(
                    kind="fix_entity_literal",
                    target=val,
                    replacement=matched,
                    confidence=0.80,
                    rationale=f"Token-overlap match for {label}.{prop}: '{val}' -> '{matched}'.",
                    metadata={"label": label, "prop": prop},
                )
        return None

    @staticmethod
    def _try_relocate_property(
        query: str,
        bad_prop: str,
        bad_label: str | None,
        bad_var: str | None,
        is_inline: bool,
        schema: GraphSchema,
    ) -> RepairSuggestion | None:
        try:
            ast = parse_cypher(query)
        except CypherSyntaxException:
            return None

        other_nodes: list[tuple[str | None, str, dict[str, Any]]] = []
        bad_val: Any = None
        for pat in ast.patterns:
            for np in pat.nodes:
                if np.label == bad_label and (bad_var is None or np.var == bad_var):
                    if bad_prop in np.properties:
                        bad_val = np.properties[bad_prop]
                elif np.label and bad_prop in schema.node_properties(np.label):
                    other_nodes.append((np.var, np.label, np.properties))

        if not other_nodes:
            return None
        target_var, target_lbl, target_props = other_nodes[0]
        if is_inline and bad_label:
            already_present = bad_prop in target_props
            return RepairSuggestion(
                kind="relocate_property",
                target=bad_prop,
                replacement=bad_prop,
                confidence=0.94,
                rationale=(
                    f"Property '{bad_prop}' does not exist on ':{bad_label}' but belongs to "
                    f"bound node ':{target_lbl}'; relocate inline filter."
                ),
                metadata={
                    "bad_var": bad_var,
                    "bad_label": bad_label,
                    "target_var": target_var,
                    "target_label": target_lbl,
                    "prop": bad_prop,
                    "val": bad_val,
                    "drop_only": already_present,
                    "inline": True,
                },
            )
        if not is_inline and bad_var and target_var:
            return RepairSuggestion(
                kind="relocate_property",
                target=f"{bad_var}.{bad_prop}",
                replacement=f"{target_var}.{bad_prop}",
                confidence=0.90,
                rationale=(
                    f"Property '{bad_prop}' does not exist on '{bad_var}' (:{bad_label}); "
                    f"relocate to bound variable '{target_var}' (:{target_lbl})."
                ),
                metadata={
                    "bad_var": bad_var,
                    "target_var": target_var,
                    "prop": bad_prop,
                    "inline": False,
                },
            )
        return None

    @staticmethod
    def _check_cross_node_entity(
        cur_var: str | None,
        cur_label: str,
        prop: str,
        val: str,
        bound_nodes: list[tuple[str | None, str]],
        entity_values: dict[str, dict[str, list[Any]]],
    ) -> RepairSuggestion | None:
        cur_vals = {str(v) for v in entity_values.get(cur_label, {}).get(prop, [])}
        if val in cur_vals:
            return None
        for other_var, other_lbl in bound_nodes:
            if other_lbl == cur_label:
                continue
            for o_prop, o_vals in entity_values.get(other_lbl, {}).items():
                if val in {str(v) for v in o_vals}:
                    return RepairSuggestion(
                        kind="relocate_entity_filter",
                        target=val,
                        replacement=val,
                        confidence=0.92,
                        rationale=(
                            f"Value '{val}' does not exist on {cur_label}.{prop} but matches "
                            f"{other_lbl}.{o_prop} on bound node ':{other_lbl}'."
                        ),
                        metadata={
                            "bad_var": cur_var,
                            "bad_label": cur_label,
                            "bad_prop": prop,
                            "target_var": other_var,
                            "target_label": other_lbl,
                            "target_prop": o_prop,
                            "val": val,
                        },
                    )
        return None

    # ----------------------------- Helper Matchers -----------------------------

    def _suggest_best_label(
        self,
        bad_lbl: str,
        inline_props: set[str],
        var_name: str | None,
        query: str,
        schema: GraphSchema,
    ) -> str | None:
        valid = schema.all_labels()
        if not valid:
            return None

        # Check synonym priors first
        for cand in _LABEL_SYNONYM_PRIORS.get(bad_lbl, []):
            if cand in valid:
                return cand

        # Check property overlap from inline props and var.prop usage
        used_props = set(inline_props)
        if var_name:
            used_props.update(re.findall(rf"\b{re.escape(var_name)}\.([A-Za-z_][A-Za-z0-9_]*)", query))
        if used_props:
            scored = sorted(
                valid,
                key=lambda l: (
                    len(used_props & schema.node_properties(l)),
                    difflib.SequenceMatcher(None, bad_lbl.lower(), l.lower()).ratio(),
                ),
                reverse=True,
            )
            if len(used_props & schema.node_properties(scored[0])) > 0:
                return scored[0]

        close = difflib.get_close_matches(bad_lbl, valid, n=1, cutoff=0.3)
        if close:
            return close[0]
        return max(
            valid,
            key=lambda l: difflib.SequenceMatcher(None, bad_lbl.lower(), l.lower()).ratio(),
        )

    def _suggest_best_relationship(
        self,
        bad_rel: str,
        src_label: str | None,
        tgt_label: str | None,
        cur_dir: str,
        schema: GraphSchema,
    ) -> tuple[RelationshipSpec | None, bool]:
        """Return (best RelationshipSpec, whether arrow direction needs flipping)."""
        # 1. Exact endpoint pair in current direction
        fwd_pair = (
            schema.valid_rels_for_pair(src_label, tgt_label)
            if cur_dir in ("OUT", "BOTH")
            else schema.valid_rels_for_pair(tgt_label, src_label)
        )
        if src_label and tgt_label and fwd_pair:
            if len(fwd_pair) == 1:
                return fwd_pair[0], False
            best = max(
                fwd_pair,
                key=lambda r: difflib.SequenceMatcher(None, bad_rel.upper(), r.rel_type).ratio(),
            )
            return best, False

        # 2. Exact endpoint pair in flipped direction!
        rev_pair = (
            schema.valid_rels_for_pair(tgt_label, src_label)
            if cur_dir in ("OUT", "BOTH")
            else schema.valid_rels_for_pair(src_label, tgt_label)
        )
        if src_label and tgt_label and rev_pair:
            best = max(
                rev_pair,
                key=lambda r: difflib.SequenceMatcher(None, bad_rel.upper(), r.rel_type).ratio(),
            )
            return best, True

        # 3. Synonym prior + known single endpoint
        for prior_rel in _REL_SYNONYM_PRIORS.get(bad_rel.upper(), []):
            specs = schema.find_rel_specs(prior_rel)
            if specs:
                spec = specs[0]
                flip = False
                if cur_dir == "OUT" and (
                    (src_label and spec.target_label == src_label and spec.source_label != src_label)
                    or (tgt_label and spec.source_label == tgt_label and spec.target_label != tgt_label)
                ):
                    flip = True
                elif cur_dir == "IN" and (
                    (src_label and spec.source_label == src_label and spec.target_label != src_label)
                    or (tgt_label and spec.target_label == tgt_label and spec.source_label != tgt_label)
                ):
                    flip = True
                return spec, flip

        # 4. Sequence similarity over schema relationships compatible with known endpoint
        candidates = schema.relationships
        if src_label or tgt_label:
            filtered = [
                r
                for r in schema.relationships
                if (src_label is None or r.source_label == src_label or r.target_label == src_label)
                and (tgt_label is None or r.source_label == tgt_label or r.target_label == tgt_label)
            ]
            if filtered:
                candidates = filtered

        best = max(
            candidates,
            key=lambda r: difflib.SequenceMatcher(None, bad_rel.upper(), r.rel_type).ratio(),
        )
        flip = False
        if cur_dir == "OUT" and src_label and best.target_label == src_label and best.source_label != src_label:
            flip = True
        elif cur_dir == "IN" and src_label and best.source_label == src_label and best.target_label != src_label:
            flip = True
        return best, flip

    @staticmethod
    def _suggest_best_property(bad_prop: str, candidates: list[str]) -> str | None:
        if not candidates:
            return None
        lower_bad = bad_prop.lower()
        for prior in _PROP_SYNONYM_PRIORS.get(lower_bad, []):
            if prior in candidates:
                return prior
        # Strip common label prefixes (e.g. paper_citations -> citations, author_name -> name)
        stripped = re.sub(r"^(?:paper|author|venue|employee|project|client|compound|gene|disease|trial)_", "", lower_bad)
        if stripped in candidates:
            return stripped
        for prior in _PROP_SYNONYM_PRIORS.get(stripped, []):
            if prior in candidates:
                return prior

        close = difflib.get_close_matches(bad_prop, candidates, n=1, cutoff=0.35)
        if close:
            return close[0]
        return max(
            candidates,
            key=lambda c: difflib.SequenceMatcher(None, lower_bad, c.lower()).ratio(),
        )

    @staticmethod
    def _describe_rel_specs(rel_type: str, schema: GraphSchema) -> str:
        specs = schema.find_rel_specs(rel_type)
        if not specs:
            return "(none)"
        return ", ".join(f"(:{s.source_label})-[:{s.rel_type}]->(:{s.target_label})" for s in specs)

    def _infer_schema_diff_from_ast(
        self, query: str, schema: GraphSchema, error_message: str
    ) -> tuple[str, dict[str, Any]]:
        """Fallback AST schema diff when executing against LiveNeo4jBackend."""
        try:
            ast = parse_cypher(query)
        except CypherSyntaxException:
            return "unknown_relationship", {}

        all_labels = set(schema.all_labels())
        all_rels = set(schema.all_rel_types())
        var_labels: dict[str, str | None] = {}
        for pat in ast.patterns:
            for np in pat.nodes:
                if np.label and np.label not in all_labels:
                    return "unknown_label", {
                        "subtype": "unknown_label",
                        "label": np.label,
                        "var": np.var,
                        "inline_props": list(np.properties.keys()),
                    }
                if np.var:
                    var_labels[np.var] = np.label or var_labels.get(np.var)

        for pat in ast.patterns:
            for idx, rp in enumerate(pat.rels):
                ln, rn = pat.nodes[idx], pat.nodes[idx + 1]
                l_lbl = ln.label or (var_labels.get(ln.var) if ln.var else None)
                r_lbl = rn.label or (var_labels.get(rn.var) if rn.var else None)
                for rt in rp.rel_types:
                    if rt not in all_rels:
                        return "unknown_relationship", {
                            "subtype": "unknown_relationship",
                            "rel_type": rt,
                            "src_label": l_lbl,
                            "tgt_label": r_lbl,
                            "direction": rp.direction,
                        }
                    specs = schema.find_rel_specs(rt)
                    if rp.direction == "OUT":
                        fwd = any(
                            (l_lbl is None or s.source_label == l_lbl)
                            and (r_lbl is None or s.target_label == r_lbl)
                            for s in specs
                        )
                        if not fwd:
                            return "inverted_direction", {
                                "subtype": "inverted_direction",
                                "rel_type": rt,
                                "src_label": l_lbl,
                                "tgt_label": r_lbl,
                                "direction": "OUT",
                                "expected_direction": "IN",
                            }
        return "unknown_property", {"subtype": "unknown_property", "property": error_message}

    @staticmethod
    def _format_prompt(
        error_type: str,
        error_message: str,
        suggestions: list[RepairSuggestion],
        schema: GraphSchema,
    ) -> str:
        lines = [
            f"[Execution Feedback] {error_type}: {error_message}",
            "Schema Diff Diagnostics:",
        ]
        if suggestions:
            for idx, s in enumerate(suggestions, 1):
                lines.append(f"  {idx}. [{s.kind}] {s.rationale}")
        else:
            lines.append("  - No automated structural diff matched; verify labels, edge directions, and literals against schema.")
        lines.append("Allowed Graph Schema:")
        lines.append(schema.to_prompt_string())
        return "\n".join(lines)
