from pathlib import Path
from urllib.request import urlretrieve

if __name__ == '__main__':
    target = Path('data/input.txt')
    target.parent.mkdir(exist_ok=True)
    urlretrieve('https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt', target)
    print(f'Saved {target}')
