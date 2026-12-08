from dataclasses import dataclass

@dataclass
class Config:
    embedding_dim: int = 128
    num_heads: int = 4
    num_layers: int = 2
    block_size: int = 64
    batch_size: int = 32
    learning_rate: float = 3e-4
    max_steps: int = 5000
    eval_interval: int = 100
    eval_batches: int = 10
    grad_clip: float = 1.0
    attention: str = 'sdpa'
    seed: int = 42
