import torch
from torch import nn
from .attention import CausalSelfAttention

class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads, block_size):
        super().__init__()
        if embedding_dim % num_heads:
            raise ValueError('embedding_dim must be divisible by num_heads')
        self.heads = nn.ModuleList([CausalSelfAttention(embedding_dim, embedding_dim // num_heads, block_size) for _ in range(num_heads)])
        self.proj = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        return self.proj(torch.cat([head(x) for head in self.heads], dim=-1))
