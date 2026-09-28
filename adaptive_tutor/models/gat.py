import torch
from torch import nn
import torch.nn.functional as F


class GATLayer(nn.Module):
    """Small standard-PyTorch multi-head graph attention layer."""
    def __init__(self, in_dim, out_dim, heads=4, dropout=0.2):
        super().__init__()
        self.heads, self.out_dim, self.dropout = heads, out_dim, dropout
        self.proj = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, out_dim))
        self.att_dst = nn.Parameter(torch.empty(heads, out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.xavier_uniform_(self.att_src); nn.init.xavier_uniform_(self.att_dst)

    def forward(self, x, edge_index):
        n = x.shape[0]
        src, dst = edge_index
        z = self.proj(x).view(n, self.heads, self.out_dim)
        logits = F.leaky_relu((z[src] * self.att_src).sum(-1) + (z[dst] * self.att_dst).sum(-1), .2)
        expanded_dst = dst[:, None].expand(-1, self.heads)
        maxima = torch.full((n, self.heads), -torch.inf, dtype=logits.dtype, device=x.device)
        maxima.scatter_reduce_(0, expanded_dst, logits, reduce="amax", include_self=True)
        exp = (logits - maxima[dst]).exp()
        denom = torch.zeros((n, self.heads), dtype=x.dtype, device=x.device).index_add_(0, dst, exp)
        alpha = F.dropout(exp / denom[dst].clamp_min(1e-12), p=self.dropout, training=self.training)
        messages = alpha.unsqueeze(-1) * z[src]
        aggregate = torch.zeros((n, self.heads, self.out_dim), dtype=x.dtype, device=x.device).index_add_(0, dst, messages)
        return aggregate.mean(dim=1) + self.bias


class GATEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, output_dim=128, num_layers=2, num_heads=4, dropout=.2):
        super().__init__()
        if num_layers < 1: raise ValueError("num_layers must be >= 1")
        dims = [input_dim] + ([hidden_dim] * (num_layers - 1)) + [output_dim]
        self.layers = nn.ModuleList(GATLayer(dims[i], dims[i + 1], num_heads, dropout) for i in range(num_layers))
        self.dropout = dropout

    def forward(self, x, edge_index):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if i < len(self.layers) - 1: x = F.dropout(F.elu(x), p=self.dropout, training=self.training)
        return x
