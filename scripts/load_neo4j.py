"""Load domain property graphs from data/graphs.json into a running Neo4j 5 instance."""

from __future__ import annotations

import argparse
from pathlib import Path

from healing_cypher.cypher.neo4j_backend import LiveNeo4jBackend
from healing_cypher.data.graphs import load_graphs_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Load graphs.json domain into Neo4j")
    parser.add_argument(
        "--domain",
        choices=["AcademicCitations", "EnterpriseOrg", "BiomedicalKG"],
        required=True,
    )
    parser.add_argument("--graphs-path", default="data/graphs.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    engines = load_graphs_json(root / args.graphs_path)
    eng = engines[args.domain]
    backend = LiveNeo4jBackend(schema=eng.get_schema())
    try:
        backend.load_from_embedded(eng, clear_existing=True)
        print(f"Loaded domain '{args.domain}' into Neo4j at {backend.uri}")
    finally:
        backend.close()


if __name__ == "__main__":
    main()
