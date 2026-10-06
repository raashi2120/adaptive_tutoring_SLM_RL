import torch
from torch import nn


class StateProjection(nn.Module):
    """Learnable linear map from a pooled GAT state to a Qwen token embedding."""

    def __init__(self, input_dim=128, hidden_dim=512, output_dim=1536):
        super().__init__()
        # hidden_dim remains accepted for backwards-compatible construction.
        self.network = nn.Linear(input_dim, output_dim)

    def forward(self, learner_embedding):
        if learner_embedding.ndim != 2:
            raise ValueError("learner_embedding must have shape [batch_size, input_dim]")
        return self.network(learner_embedding)
