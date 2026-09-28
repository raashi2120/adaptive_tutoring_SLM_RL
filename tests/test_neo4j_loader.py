import sys
import types
import unittest
from unittest.mock import patch

from adaptive_tutor.kg.neo4j_loader import load_kg


class FakeSession:
    nodes = {
        "Domain": ["python"], "Skill": ["functions", "python_fundamentals"],
        "Concept": ["function_definition", "python_syntax", "variables"],
        "Problem": ["function_definition_q5"],
    }
    edges = {
        "Domain": [("python", "CONTAINS", "python_fundamentals")],
        "Skill": [("functions", "CONTAINS", "function_definition"),
                  ("python_fundamentals", "CONTAINS", "python_syntax"),
                  ("python_fundamentals", "CONTAINS", "variables")],
        "Problem": [("function_definition", "HAS_PROBLEM", "function_definition_q5")],
        "PREREQUISITE_OF": [("variables", "PREREQUISITE_OF", "function_definition")],
    }

    def __enter__(self): return self
    def __exit__(self, *args): pass
    def run(self, query):
        for kind in self.nodes:
            if f"MATCH (n:{kind})" in query:
                return [{"id": item} for item in self.nodes[kind]]
        key = "PREREQUISITE_OF" if "PREREQUISITE_OF" in query else "Problem" if "HAS_PROBLEM" in query else "Domain" if "(d:Domain)" in query else "Skill"
        return [{"a": a, "rel": rel, "b": b} for a, rel, b in self.edges[key]]


class FakeDriver:
    def verify_connectivity(self): pass
    def session(self, database): return FakeSession()
    def __enter__(self): return self
    def __exit__(self, *args): pass


class Neo4jLoaderTests(unittest.TestCase):
    def test_loader_fetches_actual_entity_and_relationship_types(self):
        fake_module = types.SimpleNamespace(GraphDatabase=types.SimpleNamespace(driver=lambda *args, **kwargs: FakeDriver()))
        with patch.dict(sys.modules, {"neo4j": fake_module}):
            kg = load_kg("bolt://local", "neo4j", "dummy", "neo4j")
        self.assertEqual(kg.concept_skill["function_definition"], "functions")
        self.assertEqual(kg.problem_concept["function_definition_q5"], "function_definition")
        self.assertIn(("variables", "PREREQUISITE_OF", "function_definition"), kg.edges)
        self.assertIn(("python", "CONTAINS", "python_fundamentals"), kg.edges)


if __name__ == "__main__": unittest.main()
