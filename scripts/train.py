import json
from pathlib import Path
import sys
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import yaml
import torch
from adaptive_tutor.io import read_jsonl, write_jsonl
from adaptive_tutor.kg.neo4j_loader import load_kg
from adaptive_tutor.learner.interaction_loader import load_interactions
from adaptive_tutor.learner.state_builder import build_prediction_examples
from adaptive_tutor.training.train_gat import fit
from adaptive_tutor.training.evaluate_gat import evaluate
from adaptive_tutor.graph.local_subgraph import local_subgraph
from adaptive_tutor.graph.node_features import build_node_features
from adaptive_tutor.graph.pyg_data import make_graph_data

cfg = yaml.safe_load((root / "configs/config.yaml").read_text(encoding="utf-8"))
raw = root / cfg["data"]["raw_dir"]
kg = load_kg()
interactions = load_interactions(raw / cfg["data"]["interactions_file"])
states = {name: list(read_jsonl(raw / cfg["data"][key])) for name, key in
          (("train", "train_states_file"), ("val", "validation_states_file"), ("test", "test_states_file"))}
splits = {name: {r["learner_id"] for r in rows} for name, rows in states.items()}
examples = build_prediction_examples(interactions, splits, cfg["features"]["recent_window"], cfg["features"]["mastery_default"], kg)
out = root / cfg["training"]["output_dir"]
metrics, (encoder, predictor, pool, device) = fit(cfg, kg, examples, out)
metrics["test"] = evaluate(encoder, predictor, pool, examples["test"][:cfg["training"]["max_eval_examples"]], kg, cfg["kg"]["local_hops"], device)
# Emit one inspectable test example and its current-node embedding.
state, history, _target = examples["test"][0]
local = local_subgraph(kg, state["current_concept_id"], cfg["kg"]["local_hops"])
features = build_node_features(local, kg, state, history, cfg["features"]["response_time_scale_seconds"])
graph = make_graph_data(local, features)
encoder.eval(); pool.eval()
with torch.no_grad(): embedding = pool(encoder(graph.x.to(device), graph.edge_index.to(device)), graph.current_index).cpu().tolist()
example = {"learner_id": state["learner_id"], "interaction_order": state["interaction_order"],
           "current_concept": state["current_concept_id"], "current_skill": state["current_skill_id"],
           "state_features": {k: v for k, v in state.items() if k != "learner_id"}, "gat_embedding": embedding}
write_jsonl(out / "state_embeddings.jsonl", [example])
metrics["example_dimensions"] = {"local_nodes": len(local["nodes"]), "edge_index_edges_including_self_loops": graph.edge_index.shape[1],
                                  "node_features": list(graph.x.shape), "node_embeddings": [len(local["nodes"]), len(embedding)],
                                  "state_embedding": [len(embedding)]}
(out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2))
