import argparse
import torch
from src.model import MiniGPT
from src.tokenizer import CharTokenizer

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='checkpoints/model.pt')
    p.add_argument('--prompt', default='\n')
    p.add_argument('--tokens', type=int, default=300)
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--top-k', type=int, default=None)
    p.add_argument('--greedy', action='store_true')
    a = p.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckpt = torch.load(a.checkpoint, map_location=device, weights_only=True)
    c = ckpt['config']
    tokenizer = CharTokenizer(''.join(ckpt['chars']))
    model = MiniGPT(c['embedding_dim'], tokenizer.vocab_size, c['num_heads'], c['num_layers'], c['block_size'], c['attention']).to(device)
    model.load_state_dict(ckpt['model']); model.eval()
    try:
        ids = tokenizer.encode(a.prompt or '\n')
    except KeyError as e:
        p.error(f'Prompt contains an unknown character: {e}')
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    print(tokenizer.decode(model.generate(idx, a.tokens, a.temperature, a.top_k, a.greedy)[0].tolist()))

if __name__ == '__main__':
    main()
