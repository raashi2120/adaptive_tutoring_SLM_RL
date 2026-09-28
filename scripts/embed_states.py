"""Export fixed-size GAT vectors for temporal states using a trained checkpoint."""
import argparse
from pathlib import Path
import sys
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import torch
import yaml
from adaptive_tutor.io import write_jsonl
from adaptive_tutor.kg.neo4j_loader import load_kg
from adaptive_tutor.learner.interaction_loader import load_interactions
from adaptive_tutor.learner.temporal_utils import chronological_groups
from adaptive_tutor.learner.state_builder import state_from_prefix
from adaptive_tutor.graph.local_subgraph import local_subgraph
from adaptive_tutor.graph.node_features import build_node_features
from adaptive_tutor.graph.pyg_data import make_graph_data
from adaptive_tutor.training.train_gat import make_model
from adaptive_tutor.models.pooling import StatePool

parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=("all", "train", "val", "test"), default="all")
parser.add_argument("--limit", type=int, default=0, help="Optional maximum number of emitted states (0 = all)")
parser.add_argument("--checkpoint", default="artifacts/gat_checkpoint.pt")
parser.add_argument("--output", default="artifacts/state_embeddings_all.jsonl")
args = parser.parse_args()

cfg = yaml.safe_load((root / "configs/config.yaml").read_text(encoding="utf-8"))
raw = root / cfg["data"]["raw_dir"]
kg = load_kg()
groups = chronological_groups(load_interactions(raw / cfg["data"]["interactions_file"]))
split_keys = {"train": "train_states_file", "val": "validation_states_file", "test": "test_states_file"}
if args.split == "all": allowed = set(groups)
else:
    from adaptive_tutor.io import read_jsonl
    allowed = {r["learner_id"] for r in read_jsonl(raw / cfg["data"][split_keys[args.split]])}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
encoder, _predictor, pool = make_model(cfg, device)
checkpoint = torch.load(root / args.checkpoint, map_location=device, weights_only=False)
encoder.load_state_dict(checkpoint["encoder"]); pool.load_state_dict(checkpoint["pool"])
encoder.eval(); pool.eval()
rows = []
with torch.no_grad():
    for learner in sorted(allowed):
        events = groups[learner]
        for i, event in enumerate(events):
            history = events[:i + 1]
            state = state_from_prefix(learner, history, event, cfg["features"]["recent_window"], cfg["features"]["mastery_default"], kg)
            local = local_subgraph(kg, state["current_concept_id"], cfg["kg"]["local_hops"])
            feat = build_node_features(local, kg, state, history, cfg["features"]["response_time_scale_seconds"])
            graph = make_graph_data(local, feat)
            nodes = encoder(graph.x.to(device), graph.edge_index.to(device))
            vector = pool(nodes, graph.current_index).cpu().tolist()
            rows.append({"learner_id": learner, "interaction_order": state["interaction_order"],
                         "current_concept": state["current_concept_id"], "current_skill": state["current_skill_id"],
                         "state_features": state, "gat_embedding": vector})
            if args.limit and len(rows) >= args.limit: break
        if args.limit and len(rows) >= args.limit: break
write_jsonl(root / args.output, rows)
print(f"Wrote {len(rows)} vectors of dimension {cfg['gat']['output_dim']} to {args.output}")
