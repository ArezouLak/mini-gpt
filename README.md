# MiniGPT — A Decoder-Only Transformer from Scratch

A character-level autoregressive language model implemented in PyTorch to explore the core architecture and training principles behind GPT-style large language models. This project implements the model components directly rather than relying on pretrained models or high-level Transformer libraries.

This repository is the **non-KV-cached baseline**: each generation step recomputes attention over the active context window.

## Features

- Character-level tokenization and vocabulary reconstruction from checkpoints
- Learnable token and positional embeddings
- Manual masked causal multi-head self-attention
- Alternative vectorized attention using PyTorch scaled dot-product attention (SDPA)
- Pre-layer normalization, residual connections and GELU feed-forward networks
- Autoregressive next-token prediction with cross-entropy loss
- AdamW optimization, gradient clipping and periodic validation
- Greedy decoding, temperature sampling and top-k filtering
- Checkpoint saving and CSV loss logging
- CPU and CUDA support

## Architecture

```mermaid
flowchart TD
    A[Input token IDs] --> B[Token + positional embeddings]
    B --> C[Transformer block 1]
    C --> D[Transformer block 2]
    D --> E[Final layer normalization]
    E --> F[Linear language modeling head]
    F --> G[Vocabulary logits]
```

Each Transformer block applies pre-layer normalization, causal multi-head attention with a residual connection, and a feed-forward network with a second residual connection. The causal mask prevents each position from attending to future tokens.

## Dataset and configuration

The original experiment uses Tiny Shakespeare (1,115,394 characters, 65 unique characters), split into contiguous training (90%) and validation (10%) subsets. The vocabulary is built from the full corpus, while training windows are sampled only from the training split.

| Parameter | Value |
|---|---:|
| Embedding dimension | 128 |
| Attention heads | 4 |
| Head dimension | 32 |
| Transformer blocks | 2 |
| Context length | 64 |
| Batch size | 32 |
| Learning rate | 3e-4 |
| Optimizer | AdamW |
| Training steps | 5,000 |
| Gradient clipping max norm | 1.0 |
| Evaluation interval | 100 steps |
| Evaluation batches per split | 10 |
| Random seed | 42 |

Each training batch contains 2,048 next-token prediction targets. With a vocabulary of 65 characters, the default model has 421,697 trainable parameters.

## Installation

Requires Python 3.10+ and PyTorch 2.1+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_data.py
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. For GPU support, install a PyTorch build compatible with your CUDA environment.

## Training

```bash
python train.py
```

To train using the explicit attention implementation:

```bash
python train.py --attention manual --output checkpoints/manual
```

For a short smoke run:

```bash
python train.py --steps 10 --output checkpoints/smoke
```

Training saves model weights, configuration and vocabulary to `checkpoints/model.pt` and evaluation losses to `checkpoints/loss.csv` by default. Manual and SDPA implementations use different parameter layouts; train a separate checkpoint for each.

## Training Results

The MiniGPT model was trained from scratch on the Tiny
Shakespeare dataset using an autoregressive next-token
prediction objective.

Training and validation losses were monitored throughout
the training process to evaluate model convergence and
generalization performance.

### Training and Validation Loss Curves

![Training and Validation Loss](results/loss_plots.png)

### Trained Model Checkpoint

The trained model checkpoint is available in the
`results/` directory.

[Download trained MiniGPT model](results/minigpt_5000steps.pt)

The checkpoint can be used for autoregressive text generation
without retraining the model, provided the architecture,
tokenizer, and checkpoint format are compatible.


## Text generation

```bash
python generate.py --prompt 'ROMEO:' --tokens 300 --temperature 0.8 --top-k 20
python generate.py --prompt 'ROMEO:' --tokens 300 --greedy
```

Generation selects logits at the last sequence position, optionally scales them by temperature and filters to the top-k candidates, then selects the next token and appends it to the sequence. Each forward pass processes at most the last 64 tokens, with positions reset within the active window. No key or value tensors are retained across forward passes.

## Why a non-cached baseline?

This implementation makes the standard autoregressive inference process explicit. It repeatedly computes queries, keys and values for the active context, even for previously processed tokens. Dense attention work per forward pass scales quadratically with context length. A separate KV-cached implementation can reduce redundant computation during decoding; actual performance gains depend on hardware, sequence length and implementation details. This repository intentionally contains no KV cache or claimed speedup.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests check tokenization round trips, tensor shapes, causal masking, backward propagation, and greedy and sampled generation across both attention implementations.

## Results

Training produces a CSV file containing training and validation loss. To reproduce results, run the training command above. No numerical loss values or generated samples are claimed here without a recorded full training run for this implementation.

## Learning outcomes

- Implementing Transformer components and understanding tensor dimensions throughout attention
- Applying causal masking and next-token prediction
- Building a reproducible training and validation pipeline
- Implementing autoregressive decoding and sampling strategies
- Establishing a baseline for inference optimization through KV caching

## References

- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Radford et al. (2018), [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)
- [PyTorch scaled dot-product attention documentation](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [Tiny Shakespeare dataset, char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)

This is an educational implementation, not a pretrained GPT model or a production-scale LLM.
