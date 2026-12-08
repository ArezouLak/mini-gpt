import torch
from torch import nn
import torch.nn.functional as F
from .embeddings import GPTEmbeddings
from .transformerblock import TransformerBlock

class MiniGPT(nn.Module):
    def __init__(self, embedding_dim, vocab_size, num_heads, num_layers, block_size, attention='sdpa'):
        super().__init__()
        self.block_size = block_size
        self.embedding = GPTEmbeddings(vocab_size, block_size, embedding_dim)
        self.blocks = nn.ModuleList([TransformerBlock(embedding_dim, num_heads, block_size, attention) for _ in range(num_layers)])
        self.ln_final = nn.LayerNorm(embedding_dim)
        self.lm_head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, idx):
        if idx.ndim != 2 or not 0 < idx.size(1) <= self.block_size:
            raise ValueError('Expected (B, T) with 1 <= T <= block_size')
        x = self.embedding(idx)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_final(x))

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, greedy=False):
        if temperature <= 0 or (top_k is not None and top_k < 1) or max_new_tokens < 0:
            raise ValueError('Invalid generation parameters')
        for _ in range(max_new_tokens):
            # Recompute the entire active context on every generation step.
            logits = self(idx[:, -self.block_size:])[:, -1, :] / temperature
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
                logits = logits.masked_fill(logits < values[:, -1:], float('-inf'))
            next_token = logits.argmax(dim=-1, keepdim=True) if greedy else torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx
