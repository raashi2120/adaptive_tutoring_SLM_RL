class KnowledgeGraph:
    def __init__(self):
        self.nodes = {}  # entity id -> {id, type}
        self.edges = set()  # source, relation, target; directions retained
        self.concept_skill = {}
        self.problem_concept = {}

    def add_node(self, entity_id, entity_type):
        old = self.nodes.get(entity_id)
        if old and old["type"] != entity_type:
            raise ValueError(f"Conflicting entity type for {entity_id}")
        self.nodes[entity_id] = {"id": entity_id, "type": entity_type}

    def add_edge(self, source, relation, target):
        self.edges.add((source, relation, target))

    def ids(self, entity_type):
        return {k for k, v in self.nodes.items() if v["type"] == entity_type}

    @property
    def concepts(self): return self.ids("Concept")
    @property
    def skills(self): return self.ids("Skill")
    @property
    def problems(self): return self.ids("Problem")

    def prerequisites(self, concept):
        return sorted(a for a, rel, b in self.edges if rel == "PREREQUISITE_OF" and b == concept)

    def neighbors(self, node):
        return {b if a == node else a for a, _, b in self.edges if a == node or b == node}


def build_kg_from_states(states):
    """Derive only links explicitly present in the supplied kg_context fields."""
    contexts = {}
    for state in states:
        ctx = state.get("kg_context") or {}
        concept = state.get("current_concept_id") or ctx.get("current_concept")
        skill = state.get("current_skill_id") or ctx.get("skill_id")
        if not concept or not skill:
            continue
        value = (skill, tuple(sorted(ctx.get("prerequisites", []))),
                 tuple(sorted(ctx.get("downstream_concepts", []))),
                 tuple(sorted(ctx.get("relevant_problems", []))))
        if concept in contexts and contexts[concept] != value:
            raise ValueError(f"Conflicting supplied KG context for {concept}")
        contexts[concept] = value
    kg = KnowledgeGraph()
    for concept, (skill, prerequisites, downstream, problems) in contexts.items():
        kg.add_node(concept, "Concept")
        kg.add_node(skill, "Skill")
        kg.concept_skill[concept] = skill
        kg.add_edge(skill, "CONTAINS", concept)
        for problem in problems:
            kg.add_node(problem, "Problem")
            if problem in kg.problem_concept and kg.problem_concept[problem] != concept:
                raise ValueError(f"Problem {problem} maps to multiple concepts")
            kg.problem_concept[problem] = concept
            kg.add_edge(concept, "HAS_PROBLEM", problem)
        for prereq in prerequisites:
            kg.add_node(prereq, "Concept")
            kg.add_edge(prereq, "PREREQUISITE_OF", concept)
        for child in downstream:
            kg.add_node(child, "Concept")
            kg.add_edge(concept, "PREREQUISITE_OF", child)
    return kg
