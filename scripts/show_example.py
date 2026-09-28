import json
from pathlib import Path
import sys
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from adaptive_tutor.io import read_jsonl
from adaptive_tutor.graph.local_subgraph import local_subgraph
from adaptive_tutor.kg.neo4j_loader import load_kg

row = next(read_jsonl(root / "artifacts/state_embeddings.jsonl"))
kg = load_kg()
local = local_subgraph(kg, row["current_concept"], hops=1)
state = row["state_features"]
print(json.dumps({
    "learner_id": row["learner_id"], "interaction_order": row["interaction_order"],
    "current_problem": state["current_problem_id"], "current_concept": row["current_concept"],
    "current_skill": row["current_skill"], "current_mastery": state["current_mastery"],
    "recent_accuracy": state["recent_accuracy"], "average_response_time": state["average_response_time"],
    "prerequisite_mastery": state["prerequisite_mastery"],
    "local_nodes": [n["id"] for n in local["nodes"]], "local_edge_count": len(local["edges"]),
    "node_feature_shape": [len(local["nodes"]), 16], "node_embedding_shape": [len(local["nodes"]), len(row["gat_embedding"])],
    "state_embedding_shape": [len(row["gat_embedding"])], "embedding_first_8": row["gat_embedding"][:8]
}, indent=2))
