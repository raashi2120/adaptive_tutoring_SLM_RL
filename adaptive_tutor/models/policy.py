import torch
from torch import nn

from adaptive_tutor.models.state_projection import StateProjection


def load_frozen_gat_checkpoint(gat, checkpoint_path, map_location="cpu"):
    """Load the GAT encoder produced by train_gat.fit and freeze it for PPO."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location,
                            weights_only=False)
    gat.load_state_dict(checkpoint["encoder"])
    gat.eval()
    for parameter in gat.parameters():
        parameter.requires_grad_(False)
    return gat


class GraphQwenPolicy(nn.Module):
    """Categorical tutoring policy with a frozen GAT and PPO-trained graph prefix.

    ``qwen`` is a Hugging Face causal LM (optionally already PEFT/LoRA wrapped).
    Each sampled vocabulary token is a tutoring action; no action-label dataset is
    needed. Callers can decode sampled tokens into tutoring text/actions.
    """

    def __init__(self, gat, qwen, projection=None):
        super().__init__()
        self.gat = gat
        self.qwen = qwen
        hidden_size = getattr(qwen.config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = qwen.get_input_embeddings().weight.shape[-1]
        gat_dim = gat.layers[-1].out_dim
        self.projection = projection or StateProjection(gat_dim, output_dim=hidden_size)
        self.freeze_gat()

    def freeze_gat(self):
        self.gat.eval()
        for parameter in self.gat.parameters():
            parameter.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        # Parent .train() must never reactivate GAT dropout during PPO.
        self.gat.eval()
        return self

    def graph_representation(self, x, edge_index, current_index):
        with torch.no_grad():
            nodes = self.gat(x, edge_index)
            if isinstance(current_index, torch.Tensor) and current_index.ndim > 0:
                reps = torch.stack([nodes[i] for i in current_index.tolist()])
            else:
                reps = nodes[current_index].unsqueeze(0)
        return reps

    def forward(self, graph_representations, attention_mask=None):
        # Deliberately no detach: PPO gradients flow through projection and Qwen.
        graph_tokens = self.projection(graph_representations).unsqueeze(1)
        if attention_mask is None:
            attention_mask = torch.ones(graph_tokens.shape[:2], dtype=torch.long, device=graph_tokens.device)
        output = self.qwen(inputs_embeds=graph_tokens, attention_mask=attention_mask)
        return output.logits[:, -1, :]

    def action_distribution(self, graph_representations):
        return torch.distributions.Categorical(logits=self(graph_representations))
