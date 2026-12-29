"""Optional codec checks, run with the training dependencies."""

import tempfile
import unittest
from pathlib import Path

import torch
from littlebit import MATRICES, decode, encode, factorize
from net import SmallNet, load, pack


class Codec(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(32)
        self.model = SmallNet(32)

    def test_binary_paths(self):
        rank = 3
        paths = factorize(self.model, rank)
        data = encode(self.model, paths)
        restored = decode(data)
        # Two paths per matrix, each with 128 signs per rank and three FP16 scales.
        size = 8 + 2 * (32 * 80 + 16 * 96 + 13 * 32 + 16) + 8 * (16 * rank + 2 * (128 + rank))
        self.assertEqual(len(data), size)
        for name, p in restored.named_parameters():
            if name in MATRICES:
                a, b = paths[MATRICES.index(name)]
                expected = a() + b()
            else:
                expected = self.model.get_parameter(name).half().float()
            torch.testing.assert_close(p, expected, rtol=0, atol=0)
        for bad in (data[:3], data[:-1], data + b"0", b"xxxx" + data[4:]):
            with self.assertRaises(ValueError):
                decode(bad)

    def test_signed_nibbles(self):
        data = encode(self.model, [])
        model = decode(data)
        for name in MATRICES:
            w = self.model.get_parameter(name)
            scale = (w.abs().amax(1, keepdim=True) / 7).half().float()
            torch.testing.assert_close(model.get_parameter(name), (w / scale).round() * scale, rtol=0, atol=0)

    def test_training_matches_decoded_model(self):
        from int4_tune import student

        x = torch.randn(2, 12, 80)
        y = student(self.model, x)
        with torch.no_grad():
            restored = decode(encode(self.model, []))
            torch.testing.assert_close(y, restored(x), rtol=1e-6, atol=1e-7)
        y.sum().backward()
        for name in MATRICES:
            grad = self.model.get_parameter(name).grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0, name)

    def test_released_weights(self):
        weights = Path(__file__).resolve().parents[1] / "weights"
        with tempfile.TemporaryDirectory() as tmp:
            for width in (32, 64, 128):
                original = load(weights / f"micro-{width}.nfw")
                for suffix in ("", "-tuned"):
                    name = f"micro-{width}-int4{suffix}"
                    with self.subTest(name=name):
                        data = (weights / f"{name}.mlb").read_bytes()
                        if not suffix:
                            self.assertTrue(encode(original, []) == data)
                        model = decode(data)
                        self.assertTrue(encode(model, []) == data)
                        output = Path(tmp) / f"{name}.nfw"
                        pack(model, output)
                        self.assertTrue(output.read_bytes() == (weights / output.name).read_bytes())


if __name__ == "__main__":
    unittest.main()
