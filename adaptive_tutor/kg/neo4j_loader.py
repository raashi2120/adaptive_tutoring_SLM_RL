"""Read the project's actual KG from Neo4j Aura using credentials from .env."""
import os
from pathlib import Path

from .graph_builder import KnowledgeGraph


def _load_dotenv():
    """Load repository .env without overwriting variables already in the process."""
    env_path = Path(__file__).resolve().parents[2] / ".env"
    try:
        from dotenv import load_dotenv
        load_dotenv(env_path, override=False)
        return
    except ImportError:
        if not env_path.exists():
            return
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            value = value.strip().strip("\"'")
            os.environ.setdefault(key.strip(), value)


def load_kg(uri=None, user=None, password=None, database=None):
    _load_dotenv()
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise RuntimeError("Install project requirements to use the Neo4j KG loader") from exc
    uri = uri or os.getenv("NEO4J_URI")
    user = user or os.getenv("NEO4J_USERNAME")
    password = password or os.getenv("NEO4J_PASSWORD")
    database = database or os.getenv("NEO4J_DATABASE", "neo4j")
    if not all((uri, user, password)):
        raise ValueError("Fill NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD in .env")

    kg = KnowledgeGraph()
    node_queries = (
        ("Domain", "MATCH (n:Domain) RETURN coalesce(n.id,n.name) AS id"),
        ("Skill", "MATCH (n:Skill) RETURN coalesce(n.id,n.name) AS id"),
        ("Concept", "MATCH (n:Concept) RETURN coalesce(n.id,n.name) AS id"),
        ("Problem", "MATCH (n:Problem) RETURN coalesce(n.id,n.name) AS id"),
    )
    edge_queries = (
        "MATCH (d:Domain)-[r:CONTAINS]->(s:Skill) RETURN coalesce(d.id,d.name) AS a,type(r) AS rel,coalesce(s.id,s.name) AS b",
        "MATCH (s:Skill)-[r:CONTAINS]->(c:Concept) RETURN coalesce(s.id,s.name) AS a,type(r) AS rel,coalesce(c.id,c.name) AS b",
        "MATCH (c:Concept)-[r:HAS_PROBLEM]->(p:Problem) RETURN coalesce(c.id,c.name) AS a,type(r) AS rel,coalesce(p.id,p.name) AS b",
        "MATCH (a:Concept)-[r:PREREQUISITE_OF]->(b:Concept) RETURN coalesce(a.id,a.name) AS a,type(r) AS rel,coalesce(b.id,b.name) AS b",
    )
    with GraphDatabase.driver(uri, auth=(user, password)) as driver:
        driver.verify_connectivity()
        with driver.session(database=database) as session:
            for entity_type, query in node_queries:
                for row in session.run(query):
                    if row["id"] is not None:
                        kg.add_node(str(row["id"]), entity_type)
            for query in edge_queries:
                for row in session.run(query):
                    kg.add_edge(str(row["a"]), row["rel"], str(row["b"]))
    for source, relation, target in kg.edges:
        if relation == "CONTAINS" and kg.nodes.get(source, {}).get("type") == "Skill" and kg.nodes.get(target, {}).get("type") == "Concept":
            kg.concept_skill[target] = source
        elif relation == "HAS_PROBLEM" and kg.nodes.get(source, {}).get("type") == "Concept" and kg.nodes.get(target, {}).get("type") == "Problem":
            kg.problem_concept[target] = source
    if not kg.concepts or not kg.skills or not kg.problems:
        raise ValueError("Neo4j returned an incomplete KG; check labels and relationships")
    return kg
