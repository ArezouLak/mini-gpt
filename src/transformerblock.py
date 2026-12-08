from torch import nn
from .multiheadattention import MultiHeadAttention
from .multiheadattention_sdpa import MultiHeadAttentionSDPA

class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, block_size, attention='sdpa'):
        super().__init__()
        if attention == 'sdpa':
            self.attention = MultiHeadAttentionSDPA(embedding_dim, num_heads)
        elif attention == 'manual':
            self.attention = MultiHeadAttention(embedding_dim, num_heads, block_size)
        else:
            raise ValueError('Unknown attention implementation')
        self.ln1 = nn.LayerNorm(embedding_dim)
        self.ln2 = nn.LayerNorm(embedding_dim)
        self.ffn = nn.Sequential(nn.Linear(embedding_dim, 4 * embedding_dim), nn.GELU(), nn.Linear(4 * embedding_dim, embedding_dim))

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        return x + self.ffn(self.ln2(x))
