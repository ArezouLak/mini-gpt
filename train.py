import argparse
from dataclasses import asdict
from pathlib import Path
import csv
import torch
import torch.nn.functional as F
from config import Config
from src.tokenizer import CharTokenizer
from src.model import MiniGPT

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/input.txt')
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--attention', choices=['manual', 'sdpa'], default='sdpa')
    p.add_argument('--output', default='checkpoints')
    a = p.parse_args()
    cfg = Config(max_steps=a.steps, attention=a.attention)
    torch.manual_seed(cfg.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    text = Path(a.data).read_text(encoding='utf-8')
    tokenizer = CharTokenizer(text)
    tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split = int(0.9 * len(tokens))
    train, val = tokens[:split], tokens[split:]
    if min(len(train), len(val)) <= cfg.block_size:
        raise ValueError('Both splits must exceed block_size')
    model = MiniGPT(cfg.embedding_dim, tokenizer.vocab_size, cfg.num_heads, cfg.num_layers, cfg.block_size, cfg.attention).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    rng = torch.Generator().manual_seed(cfg.seed)
    eval_rng = torch.Generator().manual_seed(cfg.seed + 1)
    def batch(data, generator):
        starts = torch.randint(len(data)-cfg.block_size, (cfg.batch_size,), generator=generator)
        x = torch.stack([data[i:i+cfg.block_size] for i in starts])
        y = torch.stack([data[i+1:i+cfg.block_size+1] for i in starts])
        return x.to(device), y.to(device)
    def loss_on(data, generator):
        x, y = batch(data, generator)
        return F.cross_entropy(model(x).reshape(-1, tokenizer.vocab_size), y.reshape(-1))
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    print(f'Device: {device}; parameters: {sum(p.numel() for p in model.parameters()):,}')
    with (out/'loss.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['step', 'train_loss', 'val_loss'])
        for step in range(cfg.max_steps + 1):
            if step % cfg.eval_interval == 0 or step == cfg.max_steps:
                model.eval()
                with torch.no_grad():
                    losses = [sum(loss_on(d, eval_rng).item() for _ in range(cfg.eval_batches))/cfg.eval_batches for d in (train, val)]
                writer.writerow([step, *losses]); f.flush()
                print(f'Step {step}: train {losses[0]:.4f}, val {losses[1]:.4f}')
                model.train()
            if step == cfg.max_steps:
                break
            optimizer.zero_grad(set_to_none=True)
            loss = loss_on(train, rng)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
    torch.save({'model': model.state_dict(), 'config': asdict(cfg), 'chars': tokenizer.chars}, out/'model.pt')

if __name__ == '__main__':
    main()
