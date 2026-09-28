import unittest
from pathlib import Path
import torch
from adaptive_tutor.io import read_jsonl
from kg_fixture import make_kg
from adaptive_tutor.learner.interaction_loader import load_interactions
from adaptive_tutor.learner.state_builder import build_states
from adaptive_tutor.graph.local_subgraph import local_subgraph
from adaptive_tutor.graph.node_features import build_node_features, FEATURE_DIM
from adaptive_tutor.graph.pyg_data import make_graph_data
from adaptive_tutor.models.gat import GATEncoder
from adaptive_tutor.models.pooling import StatePool


class GATTests(unittest.TestCase):
    def test_real_subset_forward_and_embedding_dimensions(self):
        root = Path(__file__).resolve().parents[1]
        kg = make_kg()
        events = load_interactions(root / "data/raw/interactions.jsonl")
        learner = "learner_001"
        history = [e for e in events if e["learner_id"] == learner][:3]
        state = build_states(history, kg=kg)[-1]
        local = local_subgraph(kg, state["current_concept_id"], hops=1)
        x = build_node_features(local, kg, state, history)
        graph = make_graph_data(local, x)
        model = GATEncoder(FEATURE_DIM, hidden_dim=8, output_dim=16, num_layers=2, num_heads=2, dropout=0.0)
        nodes = model(graph.x, graph.edge_index)
        vector = StatePool(16, "current")(nodes, graph.current_index)
        self.assertEqual(tuple(graph.x.shape), (len(local["nodes"]), FEATURE_DIM))
        self.assertEqual(tuple(nodes.shape), (len(local["nodes"]), 16))
        self.assertEqual(tuple(vector.shape), (16,))


if __name__ == "__main__": unittest.main()
