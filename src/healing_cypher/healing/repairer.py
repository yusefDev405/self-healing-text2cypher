"""Schema-aware single-turn Cypher query repairer driven solely by SchemaDiffReport."""

from __future__ import annotations

import re

from healing_cypher.healing.schema_diff import RepairSuggestion, SchemaDiffReport


class SchemaAwareRepairer:
    """Applies one-turn execution-guided repairs derived from SchemaDiffReport (no gold peeking)."""

    def apply_repair(self, query: str, diff: SchemaDiffReport) -> str:
        if not diff.suggestions:
            return query

        sugg = diff.suggestions[0]
        if sugg.kind == "syntax":
            return self._apply_syntax_repair(query, sugg)
        if sugg.kind == "replace_label":
            return self._apply_label_repair(query, sugg)
        if sugg.kind == "flip_direction":
            return self._apply_direction_flip(query, sugg)
        if sugg.kind == "replace_rel":
            return self._apply_rel_repair(query, sugg)
        if sugg.kind == "replace_property":
            return self._apply_property_repair(query, sugg)
        if sugg.kind == "bind_rel_var":
            return self._apply_bind_rel_var(query, sugg)
        if sugg.kind == "relocate_property":
            return self._apply_relocate_property(query, sugg)
        if sugg.kind == "relocate_entity_filter":
            return self._apply_relocate_entity_filter(query, sugg)
        if sugg.kind == "fix_entity_literal":
            return self._apply_entity_literal_repair(query, sugg)
        if sugg.kind == "soften_match":
            return self._apply_soften_match(query, sugg)
        return query

    @staticmethod
    def _apply_syntax_repair(query: str, sugg: RepairSuggestion) -> str:
        if sugg.target == query:
            return sugg.replacement.strip()
        if sugg.target in query:
            return query.replace(sugg.target, sugg.replacement, 1).strip()
        return query

    @staticmethod
    def _apply_label_repair(query: str, sugg: RepairSuggestion) -> str:
        bad = sugg.metadata.get("bad_label") or sugg.target.lstrip(":")
        good = sugg.metadata.get("good_label") or sugg.replacement.lstrip(":")
        pattern = re.compile(rf"(?<=\()[A-Za-z_][A-Za-z0-9_]*\s*:\s*{re.escape(bad)}\b|:\s*{re.escape(bad)}\b")

        def repl(m: re.Match[str]) -> str:
            text = m.group(0)
            return re.sub(rf":\s*{re.escape(bad)}\b", f":{good}", text, count=1)

        return pattern.sub(repl, query, count=1)

    @staticmethod
    def _apply_direction_flip(query: str, sugg: RepairSuggestion) -> str:
        rel_type = sugg.metadata.get("rel_type") or sugg.target
        exp_dir = sugg.metadata.get("expected_direction")
        src_lbl = sugg.metadata.get("src_label")
        tgt_lbl = sugg.metadata.get("tgt_label")

        if exp_dir == "IN":
            # Prefer matching exact endpoint labels if available
            if src_lbl and tgt_lbl:
                pat_scoped = re.compile(
                    rf"(:{re.escape(src_lbl)}\b[^)]*\))-\[(\s*[A-Za-z0-9_]*\s*:\s*{re.escape(rel_type)}[^\]]*)\]->(\([^)]*:{re.escape(tgt_lbl)}\b)"
                )
                patched, n = pat_scoped.subn(r"\1<-[\2]-\3", query, count=1)
                if n > 0:
                    return patched
            pat_out = re.compile(
                rf"-\[(\s*[A-Za-z0-9_]*\s*:\s*{re.escape(rel_type)}[^\]]*)\]->"
            )
            patched, n = pat_out.subn(r"<-[\1]-", query, count=1)
            if n > 0:
                return patched
            pat_both = re.compile(
                rf"(?<!<)-\[(\s*[A-Za-z0-9_]*\s*:\s*{re.escape(rel_type)}[^\]]*)\](?!>)-"
            )
            return pat_both.sub(r"<-[\1]-", query, count=1)

        if exp_dir == "OUT":
            if src_lbl and tgt_lbl:
                pat_scoped = re.compile(
                    rf"(:{re.escape(src_lbl)}\b[^)]*\))<-\[(\s*[A-Za-z0-9_]*\s*:\s*{re.escape(rel_type)}[^\]]*)\]-(\([^)]*:{re.escape(tgt_lbl)}\b)"
                )
                patched, n = pat_scoped.subn(r"\1-[\2]->\3", query, count=1)
                if n > 0:
                    return patched
            pat_in = re.compile(
                rf"<-\[(\s*[A-Za-z0-9_]*\s*:\s*{re.escape(rel_type)}[^\]]*)\]-"
            )
            patched, n = pat_in.subn(r"-[\1]->", query, count=1)
            if n > 0:
                return patched
            pat_both = re.compile(
                rf"(?<!<)-\[(\s*[A-Za-z0-9_]*\s*:\s*{re.escape(rel_type)}[^\]]*)\](?!>)-"
            )
            return pat_both.sub(r"-[\1]->", query, count=1)

        return query

    @staticmethod
    def _apply_rel_repair(query: str, sugg: RepairSuggestion) -> str:
        bad_rel = sugg.metadata.get("bad_rel") or sugg.target
        good_rel = sugg.metadata.get("good_rel") or sugg.replacement
        need_flip = bool(sugg.metadata.get("flip_direction", False))
        src_lbl = sugg.metadata.get("src_label")
        tgt_lbl = sugg.metadata.get("tgt_label")

        # Try scoped match with explicit source/target node labels first
        if src_lbl and tgt_lbl:
            pat_scoped = re.compile(
                rf"(:{re.escape(src_lbl)}\b[^)]*\))(<-|-)\[(\s*[A-Za-z0-9_]*\s*:\s*){re.escape(bad_rel)}(\s*(?:\{{[^}}]*\}})?\s*)\](->|-)(\([^)]*:{re.escape(tgt_lbl)}\b)"
            )

            def repl_scoped(m: re.Match[str]) -> str:
                left_node, left_arrow, prefix, suffix, right_arrow, right_node = m.groups()
                if need_flip:
                    if left_arrow == "-" and right_arrow == "->":
                        left_arrow, right_arrow = "<-", "-"
                    elif left_arrow == "<-" and right_arrow == "-":
                        left_arrow, right_arrow = "-", "->"
                elif left_arrow == "-" and right_arrow == "-":
                    spec_src = sugg.metadata.get("spec_source")
                    if spec_src:
                        if src_lbl == spec_src:
                            right_arrow = "->"
                        else:
                            left_arrow = "<-"
                return f"{left_node}{left_arrow}[{prefix}{good_rel}{suffix}]{right_arrow}{right_node}"

            patched, n = pat_scoped.subn(repl_scoped, query, count=1)
            if n > 0:
                return patched

        pat = re.compile(
            rf"(<-|-)\[(\s*[A-Za-z0-9_]*\s*:\s*){re.escape(bad_rel)}(\s*(?:\{{[^}}]*\}})?\s*)\](->|-)"
        )

        def repl(m: re.Match[str]) -> str:
            left_arrow, prefix, suffix, right_arrow = m.group(1), m.group(2), m.group(3), m.group(4)
            if need_flip:
                if left_arrow == "-" and right_arrow == "->":
                    left_arrow, right_arrow = "<-", "-"
                elif left_arrow == "<-" and right_arrow == "-":
                    left_arrow, right_arrow = "-", "->"
            elif left_arrow == "-" and right_arrow == "-":
                spec_src = sugg.metadata.get("spec_source")
                if spec_src and src_lbl:
                    if src_lbl == spec_src:
                        right_arrow = "->"
                    else:
                        left_arrow = "<-"
            return f"{left_arrow}[{prefix}{good_rel}{suffix}]{right_arrow}"

        return pat.sub(repl, query, count=1)

    @staticmethod
    def _apply_property_repair(query: str, sugg: RepairSuggestion) -> str:
        bad_prop = sugg.metadata.get("bad_prop") or sugg.target
        good_prop = sugg.metadata.get("good_prop") or sugg.replacement
        var = sugg.metadata.get("var")
        inline = bool(sugg.metadata.get("inline", False))

        if inline:
            pat = re.compile(rf"(\{{\s*(?:[A-Za-z0-9_]+\s*:\s*[^,}}]+,\s*)*){re.escape(bad_prop)}(\s*:)")
            patched, n = pat.subn(rf"\1{good_prop}\2", query, count=1)
            if n > 0:
                return patched

        if var:
            pat_var = re.compile(rf"\b{re.escape(var)}\.{re.escape(bad_prop)}\b")
            patched, n = pat_var.subn(f"{var}.{good_prop}", query)
            if n > 0:
                return patched

        return re.sub(rf"\.{re.escape(bad_prop)}\b", f".{good_prop}", query)

    @staticmethod
    def _apply_bind_rel_var(query: str, sugg: RepairSuggestion) -> str:
        var = sugg.metadata["var"]
        rt = sugg.metadata["rel_type"]
        return re.sub(rf"\[\s*:\s*{re.escape(rt)}\b", f"[{var}:{rt}", query, count=1)

    @staticmethod
    def _apply_relocate_property(query: str, sugg: RepairSuggestion) -> str:
        if not sugg.metadata.get("inline"):
            return query.replace(sugg.target, sugg.replacement)

        bad_label = sugg.metadata["bad_label"]
        target_label = sugg.metadata["target_label"]
        prop = sugg.metadata["prop"]
        val = sugg.metadata.get("val")
        drop_only = bool(sugg.metadata.get("drop_only", False))
        val_lit = repr(val) if isinstance(val, str) else str(val).lower() if isinstance(val, bool) else str(val)

        # Remove {prop: val} from (:bad_label {prop: val})
        pat_bad = re.compile(
            rf"(:{re.escape(bad_label)})\s*\{{\s*{re.escape(prop)}\s*:\s*[^}}]+\}}"
        )
        patched, n = pat_bad.subn(r"\1", query, count=1)
        if n == 0 or drop_only:
            return patched

        # Attach {prop: val} onto (:target_label)
        pat_tgt = re.compile(rf"(\([A-Za-z0-9_]*:{re.escape(target_label)})(\))")
        patched2, n2 = pat_tgt.subn(rf"\1 {{{prop}: {val_lit}}}\2", patched, count=1)
        return patched2 if n2 > 0 else patched

    @staticmethod
    def _apply_relocate_entity_filter(query: str, sugg: RepairSuggestion) -> str:
        bad_label = sugg.metadata["bad_label"]
        bad_prop = sugg.metadata["bad_prop"]
        target_label = sugg.metadata["target_label"]
        target_prop = sugg.metadata["target_prop"]
        val = sugg.metadata["val"]

        pat_bad = re.compile(
            rf"(:{re.escape(bad_label)})\s*\{{\s*{re.escape(bad_prop)}\s*:\s*['\"]{re.escape(val)}['\"]\s*\}}"
        )
        patched, n = pat_bad.subn(r"\1", query, count=1)
        if n == 0:
            return query

        pat_tgt = re.compile(rf"(\([A-Za-z0-9_]*:{re.escape(target_label)})(\))")
        patched2, n2 = pat_tgt.subn(rf"\1 {{{target_prop}: '{val}'}}\2", patched, count=1)
        return patched2 if n2 > 0 else patched

    @staticmethod
    def _apply_entity_literal_repair(query: str, sugg: RepairSuggestion) -> str:
        old_val = sugg.target
        new_val = sugg.replacement
        for quote in ("'", '"'):
            target_lit = f"{quote}{old_val}{quote}"
            if target_lit in query:
                return query.replace(target_lit, f"{quote}{new_val}{quote}", 1)
        return query

    @staticmethod
    def _apply_soften_match(query: str, sugg: RepairSuggestion) -> str:
        val = sugg.target
        for quote in ("'", '"'):
            pat = re.compile(
                rf"([A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*)\s*=\s*{quote}{re.escape(val)}{quote}"
            )
            patched, n = pat.subn(rf"\1 CONTAINS {quote}{val}{quote}", query, count=1)
            if n > 0:
                return patched
        return query
