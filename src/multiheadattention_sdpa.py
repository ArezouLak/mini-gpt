from torch import nn
import torch.nn.functional as F

class MultiHeadAttentionSDPA(nn.Module):
    """Batched multi-head attention using PyTorch SDPA, without a KV cache."""
    def __init__(self, embedding_dim, num_heads):
        super().__init__()
        if embedding_dim % num_heads:
            raise ValueError('embedding_dim must be divisible by num_heads')
        self.num_heads = num_heads
        self.head_size = embedding_dim // num_heads
        self.qkv = nn.Linear(embedding_dim, 3 * embedding_dim)
        self.proj = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = [z.reshape(b, t, self.num_heads, self.head_size).transpose(1, 2) for z in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        return self.proj(y.transpose(1, 2).contiguous().reshape(b, t, d))
