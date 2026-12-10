"""Graph schema definitions and serialization utilities."""

from __future__ import annotations

from pydantic import BaseModel, Field


class NodeSpec(BaseModel):
    """Schema specification for a node label and its typed properties."""

    label: str
    properties: dict[str, str] = Field(default_factory=dict)


class RelationshipSpec(BaseModel):
    """Schema specification for a directed relationship between two node labels."""

    rel_type: str
    source_label: str
    target_label: str
    properties: dict[str, str] = Field(default_factory=dict)


class GraphSchema(BaseModel):
    """Complete property-graph schema for one domain."""

    domain: str
    description: str = ""
    nodes: dict[str, NodeSpec] = Field(default_factory=dict)
    relationships: list[RelationshipSpec] = Field(default_factory=list)

    def all_labels(self) -> list[str]:
        return sorted(self.nodes.keys())

    def all_rel_types(self) -> list[str]:
        return sorted({rel.rel_type for rel in self.relationships})

    def node_properties(self, label: str) -> set[str]:
        spec = self.nodes.get(label)
        return set(spec.properties.keys()) if spec else set()

    def rel_properties(self, rel_type: str) -> set[str]:
        props: set[str] = set()
        for rel in self.relationships:
            if rel.rel_type == rel_type:
                props.update(rel.properties.keys())
        return props

    def find_rel_specs(self, rel_type: str) -> list[RelationshipSpec]:
        return [rel for rel in self.relationships if rel.rel_type == rel_type]

    def valid_rels_for_pair(
        self,
        source_label: str | None = None,
        target_label: str | None = None,
    ) -> list[RelationshipSpec]:
        """Return relationship specs matching optional source and target labels."""
        matches: list[RelationshipSpec] = []
        for rel in self.relationships:
            if source_label is not None and rel.source_label != source_label:
                continue
            if target_label is not None and rel.target_label != target_label:
                continue
            matches.append(rel)
        return matches

    def to_prompt_string(self) -> str:
        """Render a concise Neo4j-style schema summary for LLM or seq2seq prompts."""
        lines = [f"Domain: {self.domain}", "Node Labels:"]
        for label in self.all_labels():
            props = ", ".join(
                f"{k}: {v}" for k, v in sorted(self.nodes[label].properties.items())
            )
            lines.append(f"  (:{label} {{{props}}})")
        lines.append("Directed Relationships:")
        for rel in self.relationships:
            if rel.properties:
                props = ", ".join(f"{k}: {v}" for k, v in sorted(rel.properties.items()))
                rel_str = f"[:{rel.rel_type} {{{props}}}]"
            else:
                rel_str = f"[:{rel.rel_type}]"
            lines.append(f"  (:{rel.source_label})-{rel_str}->(:{rel.target_label})")
        return "\n".join(lines)

    def to_compact_string(self) -> str:
        """Render a single-line compact schema string for neural sequence encoders."""
        nodes_part = "; ".join(
            f"{lbl}({','.join(sorted(self.nodes[lbl].properties.keys()))})"
            for lbl in self.all_labels()
        )
        rels_part = "; ".join(
            f"{rel.source_label}-[{rel.rel_type}]->{rel.target_label}"
            for rel in self.relationships
        )
        return f"NODES: {nodes_part} | RELS: {rels_part}"
