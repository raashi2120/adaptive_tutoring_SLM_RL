from dataclasses import dataclass
import torch


@dataclass
class GraphData:
    x: torch.Tensor
    edge_index: torch.Tensor
    node_ids: list
    current_index: int


def make_graph_data(local, x):
    node_ids = [n["id"] for n in local["nodes"]]
    lookup = {node_id: i for i, node_id in enumerate(node_ids)}
    directed = set()
    for a, _, b in local["edges"]:
        i, j = lookup[a], lookup[b]
        # Preserve the KG's original source -> target direction in edge_index.
        directed.add((i, j))
    # Self loops let each node retain its own features in attention updates.
    directed.update((i, i) for i in range(len(node_ids)))
    edge_index = torch.tensor(sorted(directed), dtype=torch.long).t().contiguous()
    return GraphData(x=torch.tensor(x, dtype=torch.float32), edge_index=edge_index, node_ids=node_ids,
                     current_index=lookup[local["current_concept_id"]])
