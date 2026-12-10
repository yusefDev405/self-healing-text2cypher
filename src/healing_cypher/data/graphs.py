"""Multi-domain Neo4j-style property graphs for AcademicCitations, EnterpriseOrg, and BiomedicalKG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from healing_cypher.cypher.embedded_engine import EmbeddedCypherEngine
from healing_cypher.cypher.schema import GraphSchema, NodeSpec, RelationshipSpec


def build_academic_schema() -> GraphSchema:
    return GraphSchema(
        domain="AcademicCitations",
        description="Scholarly knowledge graph of authors, papers, publication venues, topics, and research grants.",
        nodes={
            "Author": NodeSpec(
                label="Author",
                properties={
                    "name": "str",
                    "affiliation": "str",
                    "h_index": "int",
                    "country": "str",
                },
            ),
            "Paper": NodeSpec(
                label="Paper",
                properties={
                    "title": "str",
                    "year": "int",
                    "citations": "int",
                    "open_access": "bool",
                },
            ),
            "Venue": NodeSpec(
                label="Venue",
                properties={
                    "name": "str",
                    "tier": "str",
                    "type": "str",
                    "impact_factor": "float",
                },
            ),
            "Topic": NodeSpec(
                label="Topic",
                properties={
                    "name": "str",
                    "field": "str",
                },
            ),
            "Grant": NodeSpec(
                label="Grant",
                properties={
                    "code": "str",
                    "agency": "str",
                    "amount_usd": "int",
                },
            ),
        },
        relationships=[
            RelationshipSpec(
                rel_type="AUTHORED",
                source_label="Author",
                target_label="Paper",
                properties={"position": "int", "corresponding": "bool"},
            ),
            RelationshipSpec(
                rel_type="APPEARS_IN",
                source_label="Paper",
                target_label="Venue",
                properties={"pages": "str"},
            ),
            RelationshipSpec(
                rel_type="CITES",
                source_label="Paper",
                target_label="Paper",
                properties={"section": "str"},
            ),
            RelationshipSpec(
                rel_type="COVERS",
                source_label="Paper",
                target_label="Topic",
                properties={"relevance": "float"},
            ),
            RelationshipSpec(
                rel_type="FUNDED_BY",
                source_label="Paper",
                target_label="Grant",
                properties={},
            ),
        ],
    )


def build_academic_engine() -> EmbeddedCypherEngine:
    engine = EmbeddedCypherEngine(build_academic_schema())

    authors = [
        ("auth_1", {"name": "Elena Rostova", "affiliation": "MIT", "h_index": 42, "country": "USA"}),
        ("auth_2", {"name": "Marcus Vance", "affiliation": "Stanford", "h_index": 38, "country": "USA"}),
        ("auth_3", {"name": "Kenji Takahashi", "affiliation": "University of Tokyo", "h_index": 31, "country": "Japan"}),
        ("auth_4", {"name": "Priya Nair", "affiliation": "ETH Zurich", "h_index": 29, "country": "Switzerland"}),
        ("auth_5", {"name": "Lukas Weber", "affiliation": "TU Munich", "h_index": 24, "country": "Germany"}),
        ("auth_6", {"name": "Sofia Alvarez", "affiliation": "Oxford", "h_index": 35, "country": "UK"}),
        ("auth_7", {"name": "Amir Haddad", "affiliation": "McGill", "h_index": 27, "country": "Canada"}),
        ("auth_8", {"name": "Claire Moreau", "affiliation": "INRIA", "h_index": 33, "country": "France"}),
        ("auth_9", {"name": "Daniel Kim", "affiliation": "KAIST", "h_index": 22, "country": "South Korea"}),
        ("auth_10", {"name": "Hannah Lindqvist", "affiliation": "KTH", "h_index": 19, "country": "Sweden"}),
    ]
    for nid, props in authors:
        engine.add_node(nid, "Author", props)

    venues = [
        ("ven_1", {"name": "NeurIPS", "tier": "A*", "type": "Conference", "impact_factor": 12.4}),
        ("ven_2", {"name": "ICML", "tier": "A*", "type": "Conference", "impact_factor": 11.8}),
        ("ven_3", {"name": "ACL", "tier": "A*", "type": "Conference", "impact_factor": 10.6}),
        ("ven_4", {"name": "ICLR", "tier": "A*", "type": "Conference", "impact_factor": 11.2}),
        ("ven_5", {"name": "KDD", "tier": "A*", "type": "Conference", "impact_factor": 9.5}),
        ("ven_6", {"name": "Nature Machine Intelligence", "tier": "A*", "type": "Journal", "impact_factor": 18.8}),
    ]
    for nid, props in venues:
        engine.add_node(nid, "Venue", props)

    topics = [
        ("top_1", {"name": "GraphRAG", "field": "Knowledge Retrieval"}),
        ("top_2", {"name": "Semantic Parsing", "field": "NLP"}),
        ("top_3", {"name": "QLoRA Fine-Tuning", "field": "Efficient ML"}),
        ("top_4", {"name": "Hallucination Mitigation", "field": "Trustworthy AI"}),
        ("top_5", {"name": "Knowledge Graphs", "field": "Data Management"}),
        ("top_6", {"name": "Code Generation", "field": "Program Synthesis"}),
    ]
    for nid, props in topics:
        engine.add_node(nid, "Topic", props)

    grants = [
        ("gr_1", {"code": "NSF-23104", "agency": "NSF", "amount_usd": 850000}),
        ("gr_2", {"code": "ERC-99412", "agency": "ERC", "amount_usd": 1200000}),
        ("gr_3", {"code": "DARPA-HR01", "agency": "DARPA", "amount_usd": 1500000}),
        ("gr_4", {"code": "JST-4409", "agency": "JST", "amount_usd": 420000}),
    ]
    for nid, props in grants:
        engine.add_node(nid, "Grant", props)

    papers = [
        ("pap_1", {"title": "Self-Healing Cypher Generation for GraphRAG", "year": 2024, "citations": 145, "open_access": True}),
        ("pap_2", {"title": "Schema-Guided Query Repair in Property Graphs", "year": 2024, "citations": 92, "open_access": True}),
        ("pap_3", {"title": "Quantized Low-Rank Adaptation for Semantic Parsing", "year": 2023, "citations": 310, "open_access": True}),
        ("pap_4", {"title": "Detecting Relation Hallucinations in Neural Text2Cypher", "year": 2023, "citations": 178, "open_access": False}),
        ("pap_5", {"title": "Multi-Hop Knowledge Graph Retrieval at Scale", "year": 2022, "citations": 420, "open_access": True}),
        ("pap_6", {"title": "Execution-Feedback Loops for Structured Query Synthesis", "year": 2025, "citations": 64, "open_access": True}),
        ("pap_7", {"title": "Contrastive Schema Linking for Compact Language Models", "year": 2023, "citations": 130, "open_access": False}),
        ("pap_8", {"title": "Benchmarking Open-Weights Models on Neo4j Workloads", "year": 2024, "citations": 87, "open_access": True}),
        ("pap_9", {"title": "Neural AST Verification for Safe Graph Queries", "year": 2022, "citations": 215, "open_access": False}),
        ("pap_10", {"title": "Subgraph Isomorphism Meets Dense Retrieval", "year": 2021, "citations": 510, "open_access": True}),
        ("pap_11", {"title": "Compact Adapters Outperform Zero-Shot Prompting on Cypher", "year": 2025, "citations": 48, "open_access": True}),
        ("pap_12", {"title": "Directed Edge Disambiguation in Enterprise Graphs", "year": 2023, "citations": 74, "open_access": False}),
    ]
    for nid, props in papers:
        engine.add_node(nid, "Paper", props)

    authored_edges = [
        ("auth_1", "pap_1", {"position": 1, "corresponding": True}),
        ("auth_2", "pap_1", {"position": 2, "corresponding": False}),
        ("auth_1", "pap_2", {"position": 1, "corresponding": True}),
        ("auth_4", "pap_2", {"position": 2, "corresponding": False}),
        ("auth_2", "pap_3", {"position": 1, "corresponding": True}),
        ("auth_3", "pap_3", {"position": 2, "corresponding": False}),
        ("auth_6", "pap_4", {"position": 1, "corresponding": True}),
        ("auth_1", "pap_4", {"position": 2, "corresponding": False}),
        ("auth_3", "pap_5", {"position": 1, "corresponding": True}),
        ("auth_8", "pap_5", {"position": 2, "corresponding": False}),
        ("auth_4", "pap_6", {"position": 1, "corresponding": True}),
        ("auth_5", "pap_6", {"position": 2, "corresponding": False}),
        ("auth_7", "pap_7", {"position": 1, "corresponding": True}),
        ("auth_6", "pap_7", {"position": 2, "corresponding": False}),
        ("auth_8", "pap_8", {"position": 1, "corresponding": True}),
        ("auth_9", "pap_8", {"position": 2, "corresponding": False}),
        ("auth_5", "pap_9", {"position": 1, "corresponding": True}),
        ("auth_7", "pap_9", {"position": 2, "corresponding": False}),
        ("auth_2", "pap_10", {"position": 1, "corresponding": True}),
        ("auth_6", "pap_10", {"position": 2, "corresponding": False}),
        ("auth_9", "pap_11", {"position": 1, "corresponding": True}),
        ("auth_1", "pap_11", {"position": 2, "corresponding": False}),
        ("auth_10", "pap_12", {"position": 1, "corresponding": True}),
        ("auth_5", "pap_12", {"position": 2, "corresponding": False}),
    ]
    for idx, (s, t, props) in enumerate(authored_edges, 1):
        engine.add_edge(f"ac_auth_{idx}", "AUTHORED", s, t, props)

    appears_edges = [
        ("pap_1", "ven_1", {"pages": "101-114"}),
        ("pap_2", "ven_3", {"pages": "220-232"}),
        ("pap_3", "ven_2", {"pages": "45-58"}),
        ("pap_4", "ven_3", {"pages": "88-99"}),
        ("pap_5", "ven_5", {"pages": "312-324"}),
        ("pap_6", "ven_4", {"pages": "12-26"}),
        ("pap_7", "ven_3", {"pages": "401-413"}),
        ("pap_8", "ven_1", {"pages": "510-523"}),
        ("pap_9", "ven_2", {"pages": "612-625"}),
        ("pap_10", "ven_6", {"pages": "19-34"}),
        ("pap_11", "ven_4", {"pages": "77-90"}),
        ("pap_12", "ven_5", {"pages": "140-152"}),
    ]
    for idx, (s, t, props) in enumerate(appears_edges, 1):
        engine.add_edge(f"ac_ven_{idx}", "APPEARS_IN", s, t, props)

    covers_edges = [
        ("pap_1", "top_1", {"relevance": 0.96}),
        ("pap_1", "top_2", {"relevance": 0.89}),
        ("pap_2", "top_1", {"relevance": 0.91}),
        ("pap_2", "top_5", {"relevance": 0.85}),
        ("pap_3", "top_3", {"relevance": 0.98}),
        ("pap_3", "top_2", {"relevance": 0.82}),
        ("pap_4", "top_4", {"relevance": 0.95}),
        ("pap_4", "top_2", {"relevance": 0.88}),
        ("pap_5", "top_5", {"relevance": 0.94}),
        ("pap_5", "top_1", {"relevance": 0.90}),
        ("pap_6", "top_6", {"relevance": 0.93}),
        ("pap_6", "top_4", {"relevance": 0.87}),
        ("pap_7", "top_2", {"relevance": 0.91}),
        ("pap_7", "top_3", {"relevance": 0.80}),
        ("pap_8", "top_1", {"relevance": 0.88}),
        ("pap_8", "top_5", {"relevance": 0.84}),
        ("pap_9", "top_6", {"relevance": 0.90}),
        ("pap_9", "top_4", {"relevance": 0.86}),
        ("pap_10", "top_5", {"relevance": 0.97}),
        ("pap_11", "top_3", {"relevance": 0.92}),
        ("pap_11", "top_1", {"relevance": 0.91}),
        ("pap_12", "top_5", {"relevance": 0.89}),
    ]
    for idx, (s, t, props) in enumerate(covers_edges, 1):
        engine.add_edge(f"ac_top_{idx}", "COVERS", s, t, props)

    cites_edges = [
        ("pap_1", "pap_4", {"section": "Related Work"}),
        ("pap_1", "pap_5", {"section": "Introduction"}),
        ("pap_1", "pap_3", {"section": "Methods"}),
        ("pap_2", "pap_4", {"section": "Motivation"}),
        ("pap_2", "pap_9", {"section": "Architecture"}),
        ("pap_4", "pap_9", {"section": "Background"}),
        ("pap_5", "pap_10", {"section": "Introduction"}),
        ("pap_6", "pap_1", {"section": "Evaluation"}),
        ("pap_6", "pap_2", {"section": "Methods"}),
        ("pap_7", "pap_5", {"section": "Related Work"}),
        ("pap_8", "pap_1", {"section": "Baselines"}),
        ("pap_8", "pap_3", {"section": "Setup"}),
        ("pap_11", "pap_3", {"section": "Methods"}),
        ("pap_11", "pap_8", {"section": "Results"}),
        ("pap_12", "pap_5", {"section": "Background"}),
    ]
    for idx, (s, t, props) in enumerate(cites_edges, 1):
        engine.add_edge(f"ac_cite_{idx}", "CITES", s, t, props)

    funded_edges = [
        ("pap_1", "gr_1"),
        ("pap_2", "gr_2"),
        ("pap_3", "gr_1"),
        ("pap_4", "gr_2"),
        ("pap_5", "gr_4"),
        ("pap_6", "gr_2"),
        ("pap_8", "gr_3"),
        ("pap_10", "gr_1"),
        ("pap_11", "gr_3"),
    ]
    for idx, (s, t) in enumerate(funded_edges, 1):
        engine.add_edge(f"ac_grant_{idx}", "FUNDED_BY", s, t, {})

    return engine


def build_enterprise_schema() -> GraphSchema:
    return GraphSchema(
        domain="EnterpriseOrg",
        description="Enterprise organization graph covering employees, reporting lines, departments, projects, clients, and skills.",
        nodes={
            "Employee": NodeSpec(
                label="Employee",
                properties={
                    "name": "str",
                    "role": "str",
                    "level": "str",
                    "salary_k": "int",
                    "tenure_years": "int",
                    "remote": "bool",
                },
            ),
            "Department": NodeSpec(
                label="Department",
                properties={
                    "name": "str",
                    "budget_m": "float",
                    "cost_center": "str",
                },
            ),
            "Project": NodeSpec(
                label="Project",
                properties={
                    "name": "str",
                    "status": "str",
                    "priority": "str",
                    "budget_k": "int",
                },
            ),
            "Client": NodeSpec(
                label="Client",
                properties={
                    "name": "str",
                    "industry": "str",
                    "tier": "str",
                    "country": "str",
                },
            ),
            "Skill": NodeSpec(
                label="Skill",
                properties={
                    "name": "str",
                    "category": "str",
                },
            ),
        },
        relationships=[
            RelationshipSpec(
                rel_type="ASSIGNED_TO",
                source_label="Employee",
                target_label="Project",
                properties={"allocation_pct": "int"},
            ),
            RelationshipSpec(
                rel_type="BELONGS_TO",
                source_label="Employee",
                target_label="Department",
                properties={"since": "int"},
            ),
            RelationshipSpec(
                rel_type="REPORTS_TO",
                source_label="Employee",
                target_label="Employee",
                properties={},
            ),
            RelationshipSpec(
                rel_type="DELIVERS_FOR",
                source_label="Project",
                target_label="Client",
                properties={"contract_value_k": "int"},
            ),
            RelationshipSpec(
                rel_type="CERTIFIED_IN",
                source_label="Employee",
                target_label="Skill",
                properties={"proficiency": "str"},
            ),
        ],
    )


def build_enterprise_engine() -> EmbeddedCypherEngine:
    engine = EmbeddedCypherEngine(build_enterprise_schema())

    depts = [
        ("dept_1", {"name": "AI Research", "budget_m": 4.8, "cost_center": "CC-101"}),
        ("dept_2", {"name": "Platform Engineering", "budget_m": 6.2, "cost_center": "CC-204"}),
        ("dept_3", {"name": "Data Governance", "budget_m": 2.9, "cost_center": "CC-309"}),
        ("dept_4", {"name": "Solutions Architecture", "budget_m": 3.5, "cost_center": "CC-412"}),
    ]
    for nid, props in depts:
        engine.add_node(nid, "Department", props)

    employees = [
        ("emp_1", {"name": "Nadia Patel", "role": "VP of Engineering", "level": "L8", "salary_k": 265, "tenure_years": 7, "remote": False}),
        ("emp_2", {"name": "Owen Mercer", "role": "Principal ML Engineer", "level": "L7", "salary_k": 225, "tenure_years": 5, "remote": True}),
        ("emp_3", {"name": "Chloe Lin", "role": "Staff Graph Architect", "level": "L6", "salary_k": 195, "tenure_years": 4, "remote": False}),
        ("emp_4", {"name": "Rafael Silva", "role": "Senior Backend Engineer", "level": "L5", "salary_k": 168, "tenure_years": 3, "remote": True}),
        ("emp_5", {"name": "Maya Brooks", "role": "ML Research Scientist", "level": "L6", "salary_k": 205, "tenure_years": 4, "remote": True}),
        ("emp_6", {"name": "Liam OConnor", "role": "Data Platform Lead", "level": "L6", "salary_k": 190, "tenure_years": 6, "remote": False}),
        ("emp_7", {"name": "Zara Al-Mansoor", "role": "Solutions Consultant", "level": "L5", "salary_k": 158, "tenure_years": 2, "remote": True}),
        ("emp_8", {"name": "Ethan Wright", "role": "Security Compliance Lead", "level": "L6", "salary_k": 182, "tenure_years": 5, "remote": False}),
        ("emp_9", {"name": "Sora Watanabe", "role": "Applied AI Engineer", "level": "L4", "salary_k": 145, "tenure_years": 2, "remote": True}),
        ("emp_10", {"name": "Noah Goldstein", "role": "DevOps Engineer", "level": "L5", "salary_k": 162, "tenure_years": 3, "remote": False}),
    ]
    for nid, props in employees:
        engine.add_node(nid, "Employee", props)

    projects = [
        ("proj_1", {"name": "Project Orion", "status": "Active", "priority": "High", "budget_k": 950}),
        ("proj_2", {"name": "Atlas GraphRAG", "status": "Active", "priority": "Critical", "budget_k": 1400}),
        ("proj_3", {"name": "Sentinel Audit", "status": "Completed", "priority": "Medium", "budget_k": 480}),
        ("proj_4", {"name": "Helios Mesh", "status": "Active", "priority": "High", "budget_k": 820}),
        ("proj_5", {"name": "Vega Migration", "status": "Planned", "priority": "Low", "budget_k": 310}),
    ]
    for nid, props in projects:
        engine.add_node(nid, "Project", props)

    clients = [
        ("cli_1", {"name": "Meridian Health", "industry": "Healthcare", "tier": "Enterprise", "country": "USA"}),
        ("cli_2", {"name": "Aether Bank", "industry": "Finance", "tier": "Strategic", "country": "UK"}),
        ("cli_3", {"name": "Nordic Grid", "industry": "Energy", "tier": "Enterprise", "country": "Norway"}),
        ("cli_4", {"name": "Kestrel Logistics", "industry": "Supply Chain", "tier": "Growth", "country": "Germany"}),
    ]
    for nid, props in clients:
        engine.add_node(nid, "Client", props)

    skills = [
        ("sk_1", {"name": "Neo4j Cypher", "category": "Graph Databases"}),
        ("sk_2", {"name": "PyTorch", "category": "Machine Learning"}),
        ("sk_3", {"name": "Kubernetes", "category": "Infrastructure"}),
        ("sk_4", {"name": "LLM Fine-Tuning", "category": "Machine Learning"}),
        ("sk_5", {"name": "Zero-Trust Security", "category": "Security"}),
    ]
    for nid, props in skills:
        engine.add_node(nid, "Skill", props)

    belongs = [
        ("emp_1", "dept_2", {"since": 2019}),
        ("emp_2", "dept_1", {"since": 2021}),
        ("emp_3", "dept_2", {"since": 2022}),
        ("emp_4", "dept_2", {"since": 2023}),
        ("emp_5", "dept_1", {"since": 2022}),
        ("emp_6", "dept_3", {"since": 2020}),
        ("emp_7", "dept_4", {"since": 2024}),
        ("emp_8", "dept_3", {"since": 2021}),
        ("emp_9", "dept_1", {"since": 2024}),
        ("emp_10", "dept_2", {"since": 2023}),
    ]
    for idx, (s, t, props) in enumerate(belongs, 1):
        engine.add_edge(f"ent_dept_{idx}", "BELONGS_TO", s, t, props)

    reports = [
        ("emp_2", "emp_1"),
        ("emp_3", "emp_1"),
        ("emp_6", "emp_1"),
        ("emp_7", "emp_1"),
        ("emp_4", "emp_3"),
        ("emp_10", "emp_3"),
        ("emp_5", "emp_2"),
        ("emp_9", "emp_2"),
        ("emp_8", "emp_6"),
    ]
    for idx, (s, t) in enumerate(reports, 1):
        engine.add_edge(f"ent_rep_{idx}", "REPORTS_TO", s, t, {})

    assigned = [
        ("emp_2", "proj_2", {"allocation_pct": 80}),
        ("emp_5", "proj_2", {"allocation_pct": 90}),
        ("emp_9", "proj_2", {"allocation_pct": 70}),
        ("emp_3", "proj_1", {"allocation_pct": 75}),
        ("emp_4", "proj_1", {"allocation_pct": 100}),
        ("emp_10", "proj_1", {"allocation_pct": 60}),
        ("emp_6", "proj_3", {"allocation_pct": 50}),
        ("emp_8", "proj_3", {"allocation_pct": 85}),
        ("emp_3", "proj_4", {"allocation_pct": 25}),
        ("emp_7", "proj_4", {"allocation_pct": 90}),
        ("emp_10", "proj_5", {"allocation_pct": 40}),
    ]
    for idx, (s, t, props) in enumerate(assigned, 1):
        engine.add_edge(f"ent_asg_{idx}", "ASSIGNED_TO", s, t, props)

    delivers = [
        ("proj_1", "cli_2", {"contract_value_k": 1250}),
        ("proj_2", "cli_1", {"contract_value_k": 1900}),
        ("proj_3", "cli_2", {"contract_value_k": 620}),
        ("proj_4", "cli_3", {"contract_value_k": 1050}),
        ("proj_5", "cli_4", {"contract_value_k": 410}),
    ]
    for idx, (s, t, props) in enumerate(delivers, 1):
        engine.add_edge(f"ent_del_{idx}", "DELIVERS_FOR", s, t, props)

    certified = [
        ("emp_2", "sk_2", {"proficiency": "Expert"}),
        ("emp_2", "sk_4", {"proficiency": "Expert"}),
        ("emp_3", "sk_1", {"proficiency": "Expert"}),
        ("emp_4", "sk_1", {"proficiency": "Intermediate"}),
        ("emp_5", "sk_2", {"proficiency": "Expert"}),
        ("emp_5", "sk_4", {"proficiency": "Advanced"}),
        ("emp_6", "sk_1", {"proficiency": "Advanced"}),
        ("emp_7", "sk_1", {"proficiency": "Intermediate"}),
        ("emp_8", "sk_5", {"proficiency": "Expert"}),
        ("emp_9", "sk_4", {"proficiency": "Advanced"}),
        ("emp_10", "sk_3", {"proficiency": "Expert"}),
    ]
    for idx, (s, t, props) in enumerate(certified, 1):
        engine.add_edge(f"ent_cert_{idx}", "CERTIFIED_IN", s, t, props)

    return engine


def build_biomedical_schema() -> GraphSchema:
    return GraphSchema(
        domain="BiomedicalKG",
        description="Translational biomedical knowledge graph linking compounds, target genes, diseases, pathways, and clinical trials.",
        nodes={
            "Compound": NodeSpec(
                label="Compound",
                properties={
                    "name": "str",
                    "drugbank_id": "str",
                    "molecular_weight": "float",
                    "approval_status": "str",
                    "modality": "str",
                },
            ),
            "Gene": NodeSpec(
                label="Gene",
                properties={
                    "symbol": "str",
                    "chromosome": "str",
                    "essential": "bool",
                },
            ),
            "Disease": NodeSpec(
                label="Disease",
                properties={
                    "name": "str",
                    "category": "str",
                    "prevalence_per_100k": "float",
                },
            ),
            "Pathway": NodeSpec(
                label="Pathway",
                properties={
                    "name": "str",
                    "reactome_id": "str",
                    "subsystem": "str",
                },
            ),
            "ClinicalTrial": NodeSpec(
                label="ClinicalTrial",
                properties={
                    "nct_id": "str",
                    "phase": "str",
                    "status": "str",
                    "enrollment": "int",
                },
            ),
        },
        relationships=[
            RelationshipSpec(
                rel_type="TARGETS_GENE",
                source_label="Compound",
                target_label="Gene",
                properties={"mechanism": "str", "affinity_nm": "float"},
            ),
            RelationshipSpec(
                rel_type="INDICATED_FOR",
                source_label="Compound",
                target_label="Disease",
                properties={"line_of_therapy": "str"},
            ),
            RelationshipSpec(
                rel_type="ASSOCIATED_WITH_DISEASE",
                source_label="Gene",
                target_label="Disease",
                properties={"evidence_score": "float"},
            ),
            RelationshipSpec(
                rel_type="PARTICIPATES_IN",
                source_label="Gene",
                target_label="Pathway",
                properties={"role": "str"},
            ),
            RelationshipSpec(
                rel_type="EVALUATES",
                source_label="ClinicalTrial",
                target_label="Compound",
                properties={"arm": "str"},
            ),
        ],
    )


def build_biomedical_engine() -> EmbeddedCypherEngine:
    engine = EmbeddedCypherEngine(build_biomedical_schema())

    compounds = [
        ("cmp_1", {"name": "Imatinib", "drugbank_id": "DB00619", "molecular_weight": 493.6, "approval_status": "Approved", "modality": "Small Molecule"}),
        ("cmp_2", {"name": "Osimertinib", "drugbank_id": "DB09330", "molecular_weight": 499.6, "approval_status": "Approved", "modality": "Small Molecule"}),
        ("cmp_3", {"name": "Venetoclax", "drugbank_id": "DB11581", "molecular_weight": 868.4, "approval_status": "Approved", "modality": "Small Molecule"}),
        ("cmp_4", {"name": "Trastuzumab", "drugbank_id": "DB00072", "molecular_weight": 145531.5, "approval_status": "Approved", "modality": "Biologic"}),
        ("cmp_5", {"name": "Sotorasib", "drugbank_id": "DB15569", "molecular_weight": 560.6, "approval_status": "Approved", "modality": "Small Molecule"}),
        ("cmp_6", {"name": "Metformin", "drugbank_id": "DB00331", "molecular_weight": 129.2, "approval_status": "Approved", "modality": "Small Molecule"}),
        ("cmp_7", {"name": "Olaparib", "drugbank_id": "DB09074", "molecular_weight": 434.5, "approval_status": "Approved", "modality": "Small Molecule"}),
        ("cmp_8", {"name": "Nirmatrelvir", "drugbank_id": "DB16691", "molecular_weight": 499.5, "approval_status": "Approved", "modality": "Small Molecule"}),
        ("cmp_9", {"name": "Selpercatinib", "drugbank_id": "DB15685", "molecular_weight": 525.6, "approval_status": "Phase 3", "modality": "Small Molecule"}),
    ]
    for nid, props in compounds:
        engine.add_node(nid, "Compound", props)

    genes = [
        ("gen_1", {"symbol": "EGFR", "chromosome": "7p11.2", "essential": True}),
        ("gen_2", {"symbol": "ABL1", "chromosome": "9q34.12", "essential": True}),
        ("gen_3", {"symbol": "BCL2", "chromosome": "18q21.33", "essential": False}),
        ("gen_4", {"symbol": "ERBB2", "chromosome": "17q12", "essential": True}),
        ("gen_5", {"symbol": "KRAS", "chromosome": "12p12.1", "essential": True}),
        ("gen_6", {"symbol": "BRCA1", "chromosome": "17q21.31", "essential": True}),
        ("gen_7", {"symbol": "PARP1", "chromosome": "1q42.12", "essential": False}),
        ("gen_8", {"symbol": "RET", "chromosome": "10q11.21", "essential": False}),
        ("gen_9", {"symbol": "PRKAA1", "chromosome": "5p13.1", "essential": False}),
    ]
    for nid, props in genes:
        engine.add_node(nid, "Gene", props)

    diseases = [
        ("dis_1", {"name": "Non-Small Cell Lung Cancer", "category": "Oncology", "prevalence_per_100k": 42.5}),
        ("dis_2", {"name": "Chronic Myeloid Leukemia", "category": "Oncology", "prevalence_per_100k": 1.8}),
        ("dis_3", {"name": "Breast Cancer", "category": "Oncology", "prevalence_per_100k": 128.0}),
        ("dis_4", {"name": "Chronic Lymphocytic Leukemia", "category": "Oncology", "prevalence_per_100k": 4.9}),
        ("dis_5", {"name": "Type 2 Diabetes", "category": "Metabolic", "prevalence_per_100k": 6200.0}),
        ("dis_6", {"name": "Ovarian Cancer", "category": "Oncology", "prevalence_per_100k": 11.2}),
    ]
    for nid, props in diseases:
        engine.add_node(nid, "Disease", props)

    pathways = [
        ("pw_1", {"name": "MAPK Signaling", "reactome_id": "R-HSA-5683057", "subsystem": "Signal Transduction"}),
        ("pw_2", {"name": "Intrinsic Apoptosis", "reactome_id": "R-HSA-109606", "subsystem": "Programmed Cell Death"}),
        ("pw_3", {"name": "DNA Double-Strand Break Repair", "reactome_id": "R-HSA-5693532", "subsystem": "DNA Repair"}),
        ("pw_4", {"name": "AMPK Energy Sensing", "reactome_id": "R-HSA-163685", "subsystem": "Metabolism"}),
        ("pw_5", {"name": "ERBB2 Receptor Signaling", "reactome_id": "R-HSA-1227986", "subsystem": "Signal Transduction"}),
    ]
    for nid, props in pathways:
        engine.add_node(nid, "Pathway", props)

    trials = [
        ("tr_1", {"nct_id": "NCT02296125", "phase": "Phase 3", "status": "Completed", "enrollment": 556}),
        ("tr_2", {"nct_id": "NCT03600883", "phase": "Phase 2", "status": "Active", "enrollment": 126}),
        ("tr_3", {"nct_id": "NCT02000622", "phase": "Phase 3", "status": "Completed", "enrollment": 302}),
        ("tr_4", {"nct_id": "NCT03157128", "phase": "Phase 3", "status": "Recruiting", "enrollment": 420}),
        ("tr_5", {"nct_id": "NCT04194944", "phase": "Phase 2", "status": "Active", "enrollment": 180}),
    ]
    for nid, props in trials:
        engine.add_node(nid, "ClinicalTrial", props)

    targets = [
        ("cmp_1", "gen_2", {"mechanism": "Inhibitor", "affinity_nm": 11.0}),
        ("cmp_2", "gen_1", {"mechanism": "Inhibitor", "affinity_nm": 4.2}),
        ("cmp_3", "gen_3", {"mechanism": "Inhibitor", "affinity_nm": 0.8}),
        ("cmp_4", "gen_4", {"mechanism": "Antagonist", "affinity_nm": 1.5}),
        ("cmp_5", "gen_5", {"mechanism": "Covalent Inhibitor", "affinity_nm": 6.4}),
        ("cmp_6", "gen_9", {"mechanism": "Activator", "affinity_nm": 240.0}),
        ("cmp_7", "gen_7", {"mechanism": "Inhibitor", "affinity_nm": 5.0}),
        ("cmp_9", "gen_8", {"mechanism": "Inhibitor", "affinity_nm": 2.1}),
    ]
    for idx, (s, t, props) in enumerate(targets, 1):
        engine.add_edge(f"bio_tgt_{idx}", "TARGETS_GENE", s, t, props)

    indicated = [
        ("cmp_1", "dis_2", {"line_of_therapy": "First-Line"}),
        ("cmp_2", "dis_1", {"line_of_therapy": "First-Line"}),
        ("cmp_3", "dis_4", {"line_of_therapy": "Second-Line"}),
        ("cmp_4", "dis_3", {"line_of_therapy": "First-Line"}),
        ("cmp_5", "dis_1", {"line_of_therapy": "Second-Line"}),
        ("cmp_6", "dis_5", {"line_of_therapy": "First-Line"}),
        ("cmp_7", "dis_6", {"line_of_therapy": "Maintenance"}),
        ("cmp_7", "dis_3", {"line_of_therapy": "Adjuvant"}),
        ("cmp_9", "dis_1", {"line_of_therapy": "Second-Line"}),
    ]
    for idx, (s, t, props) in enumerate(indicated, 1):
        engine.add_edge(f"bio_ind_{idx}", "INDICATED_FOR", s, t, props)

    gene_dis = [
        ("gen_1", "dis_1", {"evidence_score": 0.98}),
        ("gen_2", "dis_2", {"evidence_score": 0.99}),
        ("gen_3", "dis_4", {"evidence_score": 0.94}),
        ("gen_4", "dis_3", {"evidence_score": 0.97}),
        ("gen_5", "dis_1", {"evidence_score": 0.92}),
        ("gen_6", "dis_3", {"evidence_score": 0.96}),
        ("gen_6", "dis_6", {"evidence_score": 0.95}),
        ("gen_7", "dis_6", {"evidence_score": 0.88}),
        ("gen_8", "dis_1", {"evidence_score": 0.85}),
        ("gen_9", "dis_5", {"evidence_score": 0.81}),
    ]
    for idx, (s, t, props) in enumerate(gene_dis, 1):
        engine.add_edge(f"bio_gd_{idx}", "ASSOCIATED_WITH_DISEASE", s, t, props)

    participates = [
        ("gen_1", "pw_1", {"role": "Upstream Receptor"}),
        ("gen_5", "pw_1", {"role": "GTPase Switch"}),
        ("gen_8", "pw_1", {"role": "Receptor Tyrosine Kinase"}),
        ("gen_3", "pw_2", {"role": "Anti-Apoptotic Regulator"}),
        ("gen_6", "pw_3", {"role": "Homologous Recombination"}),
        ("gen_7", "pw_3", {"role": "Base Excision Sensor"}),
        ("gen_9", "pw_4", {"role": "Catalytic Subunit"}),
        ("gen_4", "pw_5", {"role": "Core Receptor"}),
        ("gen_1", "pw_5", {"role": "Heterodimer Partner"}),
    ]
    for idx, (s, t, props) in enumerate(participates, 1):
        engine.add_edge(f"bio_pw_{idx}", "PARTICIPATES_IN", s, t, props)

    evaluates = [
        ("tr_1", "cmp_2", {"arm": "Experimental"}),
        ("tr_2", "cmp_5", {"arm": "Monotherapy"}),
        ("tr_3", "cmp_7", {"arm": "Maintenance"}),
        ("tr_4", "cmp_9", {"arm": "Targeted"}),
        ("tr_5", "cmp_3", {"arm": "Combination"}),
    ]
    for idx, (s, t, props) in enumerate(evaluates, 1):
        engine.add_edge(f"bio_tr_{idx}", "EVALUATES", s, t, props)

    return engine


def build_all_engines() -> dict[str, EmbeddedCypherEngine]:
    """Build all 3 domain EmbeddedCypherEngine instances."""
    return {
        "AcademicCitations": build_academic_engine(),
        "EnterpriseOrg": build_enterprise_engine(),
        "BiomedicalKG": build_biomedical_engine(),
    }


def save_graphs_json(path: str | Path, engines: dict[str, EmbeddedCypherEngine] | None = None) -> Path:
    engines = engines or build_all_engines()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {domain: eng.to_dict() for domain, eng in engines.items()}
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return out_path


def load_graphs_json(path: str | Path) -> dict[str, EmbeddedCypherEngine]:
    with Path(path).open("r", encoding="utf-8") as fh:
        payload: dict[str, Any] = json.load(fh)
    return {domain: EmbeddedCypherEngine.from_dict(data) for domain, data in payload.items()}
