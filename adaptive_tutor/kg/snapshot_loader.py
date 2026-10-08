"""Load a KnowledgeGraph from Neo4j Browser query-table JSON exports."""
import json
from pathlib import Path

from .graph_builder import KnowledgeGraph


def load_kg_snapshot(path):
    """Load nodes and relationships exported as rows containing ``a``, ``r``, ``b``.

    Each node is expected to have a ``properties.id`` (or ``properties.name``)
    and one of the graph labels used by the Neo4j loader. Relationship rows
    are the authoritative source; duplicate nodes across rows are expected.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as snapshot_file:
        rows = json.load(snapshot_file)
    if not isinstance(rows, list):
        raise ValueError(f"KG snapshot must contain a JSON array: {path}")

    kg = KnowledgeGraph()

    def add_export_node(node):
        if not isinstance(node, dict):
            raise ValueError("Each relationship row must include node objects 'a' and 'b'")
        props = node.get("properties") or {}
        entity_id = props.get("id") or props.get("name")
        labels = node.get("labels") or []
        if entity_id is None or not labels:
            raise ValueError("Snapshot nodes need an id/name property and at least one label")
        entity_type = next((label for label in labels
                            if label in {"Domain", "Skill", "Concept", "Problem"}), None)
        if entity_type is None:
            raise ValueError(f"Unsupported KG node labels: {labels}")
        kg.add_node(str(entity_id), entity_type)
        return str(entity_id)

    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("r"), dict):
            raise ValueError(f"Snapshot row {index} must contain relationship object 'r'")
        source = add_export_node(row.get("a"))
        target = add_export_node(row.get("b"))
        relation = row["r"].get("type")
        if not relation:
            raise ValueError(f"Snapshot row {index} has no relationship type")
        kg.add_edge(source, str(relation), target)

    for source, relation, target in kg.edges:
        if (relation == "CONTAINS"
                and kg.nodes[source]["type"] == "Skill"
                and kg.nodes[target]["type"] == "Concept"):
            kg.concept_skill[target] = source
        elif (relation == "HAS_PROBLEM"
              and kg.nodes[source]["type"] == "Concept"
              and kg.nodes[target]["type"] == "Problem"):
            kg.problem_concept[target] = source

    if not kg.concepts or not kg.skills or not kg.problems:
        raise ValueError("Snapshot does not contain concepts, skills, and problems")
    return kg
