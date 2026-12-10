"""Tests for Cypher subset parser, schema validation, and NetworkX executor."""

from __future__ import annotations

from healing_cypher.data.graphs import (
    build_academic_engine,
    build_biomedical_engine,
    build_enterprise_engine,
)


def test_academic_multihop_and_aggregations() -> None:
    eng = build_academic_engine()
    res = eng.execute(
        "MATCH (a:Author)-[:AUTHORED]->(p:Paper)-[:APPEARS_IN]->(v:Venue) "
        "WHERE p.year >= 2023 RETURN v.name AS venue, COUNT(DISTINCT p) AS papers "
        "ORDER BY papers DESC LIMIT 3"
    )
    assert res.success is True
    assert res.error_type is None
    assert len(res.records) == 3
    assert res.columns == ["venue", "papers"]
    assert res.records[0]["papers"] >= res.records[1]["papers"]


def test_enterprise_where_operators_and_collect() -> None:
    eng = build_enterprise_engine()
    res = eng.execute(
        "MATCH (e:Employee)-[r:CERTIFIED_IN]->(s:Skill) "
        "WHERE r.proficiency = 'Expert' AND s.category IN ['Machine Learning', 'Graph Databases'] "
        "RETURN COLLECT(DISTINCT e.name) AS experts"
    )
    assert res.success is True
    assert len(res.records) == 1
    assert "Owen Mercer" in res.records[0]["experts"]
    assert "Chloe Lin" in res.records[0]["experts"]


def test_biomedical_reverse_pattern_and_avg() -> None:
    eng = build_biomedical_engine()
    res = eng.execute(
        "MATCH (d:Disease {name: 'Breast Cancer'})<-[:ASSOCIATED_WITH_DISEASE]-(g:Gene) "
        "RETURN g.symbol ORDER BY g.symbol ASC"
    )
    assert res.success is True
    assert [r["g.symbol"] for r in res.records] == ["BRCA1", "ERBB2"]

    avg_res = eng.execute(
        "MATCH (c:Compound)-[r:TARGETS_GENE]->(g:Gene) "
        "WHERE r.mechanism = 'Inhibitor' RETURN AVG(r.affinity_nm) AS avg_aff"
    )
    assert avg_res.success is True
    assert avg_res.records[0]["avg_aff"] > 0


def test_syntax_error_detection_cases() -> None:
    eng = build_academic_engine()
    bad_queries = [
        "",
        "SELECT * FROM Paper",
        "```cypher\nMATCH (p:Paper) RETURN p.title\n```",
        "MATCH (a:Author)-[AUTHORED]->(p:Paper) RETURN p.title",
        "MATCH (p:Paper) WHERE p.year == 2024 RETURN p.title",
        "MATCH (p:Paper) WHERE p.year != 2024 RETURN p.title",
        "MATCH (p:Paper RETURN p.title",
        "MATCH (p:Paper) RETURN p.year, COUNT(p) GROUP BY p.year",
    ]
    for q in bad_queries:
        res = eng.execute(q)
        assert res.success is False
        assert res.error_type == "CypherSyntaxError", f"Expected syntax error for: {q}"


def test_empty_result_detection() -> None:
    eng = build_academic_engine()
    res = eng.execute("MATCH (p:Paper) WHERE p.title = 'Nonexistent Paper Title' RETURN p.title")
    assert res.success is False
    assert res.error_type == "EmptyResult"
    assert res.records == []
