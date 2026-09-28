import torch
from torch import nn


class StatePool(nn.Module):
    def __init__(self, dim, mode="current"):
        super().__init__()
        if mode not in {"current", "mean", "attention"}: raise ValueError(f"Unknown pooling mode {mode}")
        self.mode = mode
        self.query = nn.Parameter(torch.randn(dim)) if mode == "attention" else None

    def forward(self, node_embeddings, current_index):
        if self.mode == "current": return node_embeddings[current_index]
        if self.mode == "mean": return node_embeddings.mean(dim=0)
        weights = torch.softmax(node_embeddings @ self.query, dim=0)
        return (node_embeddings * weights[:, None]).sum(dim=0)
