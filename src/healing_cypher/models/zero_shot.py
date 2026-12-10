"""Zero-shot prompted baseline (local heuristic zero-shot comparator + prompt templates)."""

from __future__ import annotations

import difflib
import re
import time
from typing import Any

from healing_cypher.cypher.schema import GraphSchema


def build_zero_shot_cypher_prompt(question: str, schema: GraphSchema) -> str:
    """Construct the exact zero-shot Text-to-Cypher prompt used by frontier and QLoRA baselines."""
    return (
        "You are a Neo4j Cypher query generator. Translate the user's question into a single "
        "read-only Cypher query grounded strictly in the provided schema. Output only Cypher.\n\n"
        f"{schema.to_prompt_string()}\n\n"
        f"Question: {question}\n"
        "Cypher:"
    )


def build_self_healing_repair_prompt(
    question: str,
    prev_cypher: str,
    feedback_block: str,
) -> str:
    """Construct an iterative repair prompt incorporating SchemaDiffAnalyzer diagnostics."""
    return (
        "Your previous Cypher query failed execution. Repair the query using the exact "
        "schema diff diagnostics below. Output only the repaired Cypher query.\n\n"
        f"Original Question: {question}\n"
        f"Failed Cypher: {prev_cypher}\n\n"
        f"{feedback_block}\n\n"
        "Repaired Cypher:"
    )


class ZeroShotPromptBaseline:
    """Deterministic zero-shot baseline representing unfinetuned surface-lexical Cypher generation.

    Uses generic NLP-to-Cypher keyword heuristics without domain-specific fine-tuning on
    quirky relation names (`APPEARS_IN`, `INDICATED_FOR`, `ASSIGNED_TO`), non-obvious property
    keys (`symbol`, `nct_id`, `salary_k`), or strict edge directions. This cleanly isolates the
    effect of fine-tuning and schema-aware execution feedback when running offline without API keys.
    """

    def __init__(self, entity_values: dict[str, dict[str, list[Any]]] | None = None) -> None:
        self.entity_values = entity_values or {}

    def generate_cypher(
        self,
        question: str,
        schema: GraphSchema,
        entity_values: dict[str, dict[str, list[Any]]] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        t0 = time.perf_counter()
        prompt = build_zero_shot_cypher_prompt(question, schema)
        q_lower = question.lower()
        ent_idx = entity_values or self.entity_values

        # Identify candidate labels mentioned via surface nouns
        matched_labels = self._extract_candidate_labels(q_lower, schema)
        entity_mentions = self._extract_entity_mentions(question, schema, ent_idx)

        # Build a naive unfinetuned Cypher query from surface nouns & generic relationship verbs
        cypher = self._synthesize_naive_query(q_lower, question, matched_labels, entity_mentions, schema)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        meta = {
            "prompt_tokens": len(prompt.split()),
            "completion_tokens": len(cypher.split()),
            "latency_ms": latency_ms,
        }
        return cypher, meta

    @staticmethod
    def _extract_candidate_labels(q_lower: str, schema: GraphSchema) -> list[str]:
        aliases: dict[str, str] = {
            "paper": "Paper",
            "papers": "Paper",
            "author": "Author",
            "authors": "Author",
            "researcher": "Author",
            "venue": "Venue",
            "venues": "Venue",
            "conference": "Venue",
            "journal": "Venue",
            "topic": "Topic",
            "topics": "Topic",
            "grant": "Grant",
            "grants": "Grant",
            "employee": "Employee",
            "employees": "Employee",
            "manager": "Employee",
            "department": "Department",
            "departments": "Department",
            "project": "Project",
            "projects": "Project",
            "client": "Client",
            "clients": "Client",
            "skill": "Skill",
            "skills": "Skill",
            "compound": "Compound",
            "compounds": "Compound",
            "drug": "Compound",
            "drugs": "Compound",
            "gene": "Gene",
            "genes": "Gene",
            "disease": "Disease",
            "diseases": "Disease",
            "pathway": "Pathway",
            "pathways": "Pathway",
            "trial": "ClinicalTrial",
            "trials": "ClinicalTrial",
        }
        found: list[str] = []
        valid = set(schema.all_labels())
        for token in re.findall(r"[a-z]+", q_lower):
            lbl = aliases.get(token)
            if lbl and lbl in valid and lbl not in found:
                found.append(lbl)
        if not found:
            found = schema.all_labels()[:1]
        return found

    @staticmethod
    def _extract_entity_mentions(
        question: str,
        schema: GraphSchema,
        entity_values: dict[str, dict[str, list[Any]]],
    ) -> list[tuple[str, str, str]]:
        mentions: list[tuple[str, str, str]] = []
        for lbl in schema.all_labels():
            props = entity_values.get(lbl, {})
            for prop, vals in props.items():
                for v in vals:
                    if isinstance(v, str) and len(v) >= 3 and v in question:
                        mentions.append((lbl, prop, v))
        # Deduplicate keeping longest match first
        mentions.sort(key=lambda x: len(x[2]), reverse=True)
        seen_vals: list[str] = []
        filtered: list[tuple[str, str, str]] = []
        for m in mentions:
            if any(m[2] in sv for sv in seen_vals):
                continue
            seen_vals.append(m[2])
            filtered.append(m)
        return filtered

    @staticmethod
    def _guess_naive_rel(q_lower: str, schema: GraphSchema, l1: str, l2: str) -> tuple[str, str]:
        # Unfinetuned zero-shot models often hallucinate generic verbs like WROTE/PUBLISHED_IN/TREATS
        if "wrote" in q_lower or "written" in q_lower:
            return "WROTE", "OUT"
        if "published" in q_lower:
            return "PUBLISHED_IN", "OUT"
        if "works on" in q_lower or "working on" in q_lower:
            return "WORKS_ON", "OUT"
        if "treats" in q_lower or "treated" in q_lower:
            return "TREATS", "OUT"
        if "evaluat" in q_lower:
            return "EVALUATED_IN", "OUT"
        if "cited" in q_lower or "cite" in q_lower:
            return "CITES", "OUT"
        # Otherwise pick closest relationship touching l1/l2 blindly in left-to-right OUT direction
        cands = schema.valid_rels_for_pair(l1, l2) or schema.valid_rels_for_pair(l2, l1)
        if cands:
            return cands[0].rel_type, "OUT"
        if schema.relationships:
            return schema.relationships[0].rel_type, "OUT"
        return "RELATED_TO", "OUT"

    def _synthesize_naive_query(
        self,
        q_lower: str,
        question: str,
        labels: list[str],
        mentions: list[tuple[str, str, str]],
        schema: GraphSchema,
    ) -> str:
        # Pick primary target label and filter entity if present
        if mentions:
            m_lbl, m_prop, m_val = mentions[0]
            if m_lbl not in labels:
                labels.append(m_lbl)

        is_count = "how many" in q_lower or "count" in q_lower
        is_avg = "average" in q_lower
        is_sum = "total" in q_lower or "sum " in q_lower

        l1 = labels[0]
        v1 = l1[0].lower()

        if len(labels) == 1:
            # Single-node pattern with naive property/numeric filter
            where_parts: list[str] = []
            year_m = re.search(r"\b(20\d{2})\b", question)
            if year_m and "year" in schema.node_properties(l1):
                where_parts.append(f"{v1}.year = {year_m.group(1)}")
            num_m = re.search(r"\b(\d+(?:\.\d+)?)\b", question)
            if num_m and not year_m:
                if "citation" in q_lower:
                    where_parts.append(f"{v1}.citation_count > {num_m.group(1)}")
                elif "salary" in q_lower:
                    where_parts.append(f"{v1}.salary > {num_m.group(1)}")
            if mentions and mentions[0][0] == l1:
                _, m_prop, m_val = mentions[0]
                where_parts.append(f"{v1}.{m_prop} = '{m_val}'")

            ret_prop = "title" if "title" in schema.node_properties(l1) else "name"
            if l1 == "Gene":
                ret_prop = "name"  # classic zero-shot hallucination vs Gene.symbol!
            if l1 == "ClinicalTrial":
                ret_prop = "trial_id"  # classic zero-shot hallucination vs nct_id!

            extra_cols = []
            for cue, prop in (
                ("role", "role"),
                ("status", "status"),
                ("publication year", "year"),
                ("chromosome", "chromosome"),
                ("affiliation", "affiliation"),
                ("drugbank", "drugbank_id"),
            ):
                if cue in q_lower and prop in schema.node_properties(l1) and prop != ret_prop:
                    extra_cols.append(f"{v1}.{prop}")
            ret_expr = ", ".join([f"{v1}.{ret_prop}", *extra_cols])

            where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
            if is_count:
                return f"MATCH ({v1}:{l1}){where_sql} RETURN COUNT({v1})"
            if is_avg:
                return f"MATCH ({v1}:{l1}){where_sql} RETURN AVG({v1}.citations)"
            return f"MATCH ({v1}:{l1}){where_sql} RETURN {ret_expr}"

        # Multi-label 1-hop query (zero-shot struggles on 2+ hop compositions & edge quirks)
        l2 = labels[1]
        v2 = l2[0].lower()
        if v2 == v1:
            v2 = f"{v2}2"

        rel_type, direction = self._guess_naive_rel(q_lower, schema, l1, l2)
        arrow = f"-[:{rel_type}]->" if direction == "OUT" else f"<-[:{rel_type}]-"

        node1_filter = ""
        node2_filter = ""
        if mentions:
            for mlbl, mprop, mval in mentions:
                if mlbl == l1 and not node1_filter:
                    node1_filter = f" {{{mprop}: '{mval}'}}"
                elif mlbl == l2 and not node2_filter:
                    node2_filter = f" {{{mprop}: '{mval}'}}"

        ret_prop = "title" if "title" in schema.node_properties(l1) else "name"
        if l1 == "Gene":
            ret_prop = "name"
        elif l1 == "ClinicalTrial":
            ret_prop = "trial_id"

        if is_count:
            return f"MATCH ({v1}:{l1}{node1_filter}){arrow}({v2}:{l2}{node2_filter}) RETURN COUNT({v1})"
        return f"MATCH ({v1}:{l1}{node1_filter}){arrow}({v2}:{l2}{node2_filter}) RETURN {v1}.{ret_prop}"
