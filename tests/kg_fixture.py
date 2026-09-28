"""Small fixture containing only IDs and links from the supplied KG."""
from adaptive_tutor.kg.graph_builder import KnowledgeGraph


def make_kg():
    kg = KnowledgeGraph()
    for node, typ in [("python", "Domain"), ("functions", "Skill"), ("python_fundamentals", "Skill"),
                      ("function_definition", "Concept"), ("python_syntax", "Concept"), ("variables", "Concept")]:
        kg.add_node(node, typ)
    for n in ("function_definition_q1", "function_definition_q2", "function_definition_q3", "function_definition_q4", "function_definition_q5"):
        kg.add_node(n, "Problem")
        kg.problem_concept[n] = "function_definition"
        kg.add_edge("function_definition", "HAS_PROBLEM", n)
    kg.concept_skill.update({"function_definition": "functions", "python_syntax": "python_fundamentals", "variables": "python_fundamentals"})
    kg.add_edge("python", "CONTAINS", "python_fundamentals")
    kg.add_edge("python_fundamentals", "CONTAINS", "python_syntax")
    kg.add_edge("python_fundamentals", "CONTAINS", "variables")
    kg.add_edge("functions", "CONTAINS", "function_definition")
    kg.add_edge("python_syntax", "PREREQUISITE_OF", "function_definition")
    kg.add_edge("variables", "PREREQUISITE_OF", "function_definition")
    return kg
