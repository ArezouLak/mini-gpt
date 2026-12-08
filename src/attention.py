import torch
from torch import nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    """One attention head with an explicit causal mask."""
    def __init__(self, embedding_dim, head_size, block_size):
        super().__init__()
        self.query = nn.Linear(embedding_dim, head_size)
        self.key = nn.Linear(embedding_dim, head_size)
        self.value = nn.Linear(embedding_dim, head_size)
        self.register_buffer('mask', torch.ones(block_size, block_size, dtype=torch.bool).tril())

    def forward(self, x):
        q, k, v = self.query(x), self.key(x), self.value(x)
        t = x.size(1)
        scores = q @ k.transpose(-2, -1) / q.size(-1)**0.5
        scores = scores.masked_fill(~self.mask[:t, :t], float('-inf'))
        return F.softmax(scores, dim=-1) @ v
