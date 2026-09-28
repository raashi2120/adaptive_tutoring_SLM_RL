import unittest
from kg_fixture import make_kg


class KnowledgeGraphTests(unittest.TestCase):
    def test_local_fixture_preserves_explicit_relationships(self):
        kg = make_kg()
        self.assertIn(("variables", "PREREQUISITE_OF", "function_definition"), kg.edges)
        self.assertEqual(kg.concept_skill["function_definition"], "functions")
        self.assertEqual(kg.problem_concept["function_definition_q1"], "function_definition")


if __name__ == "__main__": unittest.main()
