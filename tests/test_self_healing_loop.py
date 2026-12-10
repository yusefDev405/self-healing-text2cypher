"""Tests for iterative SelfHealingLoop convergence across 1 to 3 repair turns."""

from __future__ import annotations

from healing_cypher.data.graphs import build_academic_engine, build_enterprise_engine
from healing_cypher.healing.loop import SelfHealingLoop


def test_self_healing_fixes_syntax_and_schema_across_multiple_turns() -> None:
    eng = build_academic_engine()
    loop = SelfHealingLoop(max_turns=3)

    # Deliberately introduce 3 cascading errors:
    # Turn 0 -> Syntax error (missing colon on -[PUBLISHED_IN]->)
    # Turn 1 -> Unknown rel (PUBLISHED_IN instead of APPEARS_IN)
    # Turn 2 -> Unknown property (p.citation_count instead of p.citations)
    broken = (
        "MATCH (p:Paper)-[PUBLISHED_IN]->(v:Venue {name: 'NeurIPS'}) "
        "WHERE p.citation_count > 50 RETURN p.title"
    )
    outcome = loop.run("Which NeurIPS papers have over 50 citations?", broken, eng)
    assert outcome.final_result.success is True
    assert outcome.repaired is True
    assert outcome.turns_used == 3
    assert len(outcome.trajectory) == 4
    assert outcome.trajectory[0].error_type == "CypherSyntaxError"
    assert outcome.trajectory[1].error_type == "SchemaHallucinationError"
    assert outcome.trajectory[2].error_type == "SchemaHallucinationError"
    assert outcome.trajectory[3].success is True
    assert len(outcome.final_result.records) >= 2


def test_self_healing_recovers_inverted_direction_and_case_mismatch() -> None:
    eng = build_enterprise_engine()
    loop = SelfHealingLoop(max_turns=3)

    # Inverted BELONGS_TO direction + lowercase entity literal
    broken = "MATCH (d:Department {name: 'ai research'})-[:BELONGS_TO]->(e:Employee) RETURN e.name"
    outcome = loop.run("Who belongs to AI Research?", broken, eng)
    assert outcome.final_result.success is True
    assert outcome.repaired is True
    assert outcome.turns_used <= 2
    names = {r["e.name"] for r in outcome.final_result.records}
    assert "Owen Mercer" in names


def test_self_healing_custom_repair_callback() -> None:
    eng = build_academic_engine()
    loop = SelfHealingLoop(max_turns=3)

    def mock_llm_repair(q, prev, diff, schema, turn):
        del q, prev, diff, schema, turn
        return "MATCH (p:Paper)-[:APPEARS_IN]->(v:Venue {name: 'ICML'}) RETURN p.title"

    broken = "MATCH (p:Paper)-[:PUBLISHED_IN]->(v:Venue {name: 'ICML'}) RETURN p.title"
    outcome = loop.run("Which papers appear in ICML?", broken, eng, repair_callback=mock_llm_repair)
    assert outcome.final_result.success is True
    assert outcome.turns_used == 1


def test_self_healing_stops_at_max_turns_on_unrecoverable_query() -> None:
    eng = build_academic_engine()
    loop = SelfHealingLoop(max_turns=3)
    broken = "THIS IS COMPLETELY GARBAGE TEXT NOT CYPHER"
    outcome = loop.run("Invalid?", broken, eng)
    assert outcome.final_result.success is False
    assert outcome.repaired is False
    assert outcome.turns_used <= 3


def test_self_healing_binds_missing_rel_var_and_relocates_property() -> None:
    eng = build_enterprise_engine()
    loop = SelfHealingLoop(max_turns=3)
    broken = "MATCH (e:Employee)-[:ASSIGNED_TO]->(p:Project {name: 'Project Orion'}) RETURN AVG(r.allocation_pct) AS avg_alloc"
    outcome = loop.run("Average allocation on Project Orion?", broken, eng)
    assert outcome.final_result.success is True
    assert outcome.repaired is True
    assert "[r:ASSIGNED_TO]" in outcome.final_cypher

    # Misplaced inline property on Project instead of Employee
    broken2 = "MATCH (e:Employee)-[:ASSIGNED_TO]->(p:Project {remote: true}) RETURN DISTINCT e.name"
    outcome2 = loop.run("Remote employees on projects?", broken2, eng)
    assert outcome2.final_result.success is True
    assert outcome2.repaired is True
    assert "{remote: true}" in outcome2.final_cypher

