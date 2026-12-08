import unittest
import torch
from src.model import MiniGPT
from src.tokenizer import CharTokenizer

class ModelTests(unittest.TestCase):
    def test_tokenizer(self):
        t = CharTokenizer('hello world')
        self.assertEqual(t.decode(t.encode('hello')), 'hello')

    def test_model(self):
        for attention in ('manual', 'sdpa'):
            with self.subTest(attention=attention):
                model = MiniGPT(32, 11, 4, 2, 8, attention).eval()
                x = torch.randint(0, 11, (2, 8))
                y = model(x)
                self.assertEqual(y.shape, (2, 8, 11))
                changed = x.clone(); changed[:, 4:] = (changed[:, 4:] + 1) % 11
                torch.testing.assert_close(y[:, :4], model(changed)[:, :4])
                y.mean().backward()
                self.assertIsNotNone(model.lm_head.weight.grad)
                for greedy in (True, False):
                    result = model.generate(x, 3, top_k=3, greedy=greedy)
                    self.assertEqual(result.shape, (2, 11))
                    torch.testing.assert_close(result[:, :8], x)

if __name__ == '__main__':
    unittest.main()
