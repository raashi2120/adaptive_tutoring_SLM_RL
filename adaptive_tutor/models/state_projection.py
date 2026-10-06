import torch
from torch import nn


class StateProjection(nn.Module):
    """Project GAT learner embeddings from 128 to 1536 dimensions."""

    def __init__(self, input_dim=128, hidden_dim=512, output_dim=1536):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
        )

    def forward(self, learner_embedding):
        if learner_embedding.ndim != 2:
            raise ValueError(
                "learner_embedding must have shape [batch_size, input_dim]"
            )
        return self.network(learner_embedding)
