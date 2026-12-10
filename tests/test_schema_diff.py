"""Tests for SchemaDiffAnalyzer across syntax, label, relationship, direction, property, and empty results."""

from __future__ import annotations

from healing_cypher.data.graphs import build_academic_engine, build_biomedical_engine
from healing_cypher.healing.schema_diff import SchemaDiffAnalyzer


def test_schema_diff_unknown_label() -> None:
    eng = build_academic_engine()
    analyzer = SchemaDiffAnalyzer()
    q = "MATCH (r:Researcher)-[:AUTHORED]->(p:Paper) RETURN r.name"
    res = eng.execute(q)
    assert res.error_type == "SchemaHallucinationError"
    diff = analyzer.analyze(q, res, eng.get_schema())
    assert diff.error_category == "schema_label"
    assert diff.suggestions[0].kind == "replace_label"
    assert diff.suggestions[0].replacement == ":Author"


def test_schema_diff_unknown_relationship_between_labels() -> None:
    eng = build_academic_engine()
    analyzer = SchemaDiffAnalyzer()
    q = "MATCH (p:Paper)-[:PUBLISHED_IN]->(v:Venue) RETURN p.title"
    res = eng.execute(q)
    assert res.error_type == "SchemaHallucinationError"
    diff = analyzer.analyze(q, res, eng.get_schema())
    assert diff.error_category == "schema_rel"
    assert diff.suggestions[0].kind == "replace_rel"
    assert diff.suggestions[0].replacement == "APPEARS_IN"


def test_schema_diff_inverted_direction() -> None:
    eng = build_biomedical_engine()
    analyzer = SchemaDiffAnalyzer()
    q = "MATCH (c:Compound {name: 'Osimertinib'})-[:EVALUATES]->(t:ClinicalTrial) RETURN t.nct_id"
    res = eng.execute(q)
    assert res.error_type == "SchemaHallucinationError"
    diff = analyzer.analyze(q, res, eng.get_schema())
    assert diff.error_category == "schema_direction"
    assert diff.suggestions[0].kind == "flip_direction"
    assert diff.suggestions[0].metadata["expected_direction"] == "IN"


def test_schema_diff_unknown_property() -> None:
    eng = build_biomedical_engine()
    analyzer = SchemaDiffAnalyzer()
    q = "MATCH (g:Gene) WHERE g.name = 'EGFR' RETURN g.chromosome"
    res = eng.execute(q)
    assert res.error_type == "SchemaHallucinationError"
    diff = analyzer.analyze(q, res, eng.get_schema())
    assert diff.error_category == "schema_property"
    assert diff.suggestions[0].kind == "replace_property"
    assert diff.suggestions[0].replacement == "symbol"


def test_schema_diff_empty_result_entity_case() -> None:
    eng = build_academic_engine()
    analyzer = SchemaDiffAnalyzer()
    q = "MATCH (p:Paper)-[:APPEARS_IN]->(v:Venue {name: 'neurips'}) RETURN p.title"
    res = eng.execute(q)
    assert res.error_type == "EmptyResult"
    diff = analyzer.analyze(q, res, eng.get_schema(), entity_values=eng.list_entity_values())
    assert diff.error_category == "empty_result"
    assert diff.suggestions[0].kind == "fix_entity_literal"
    assert diff.suggestions[0].replacement == "NeurIPS"
