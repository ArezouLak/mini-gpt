import torch
from torch import nn

class GPTEmbeddings(nn.Module):
    def __init__(self, vocab_size, block_size, embedding_dim):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(block_size, embedding_dim)

    def forward(self, idx):
        positions = torch.arange(idx.size(1), device=idx.device)
        return self.token_embedding(idx) + self.position_embedding(positions)
