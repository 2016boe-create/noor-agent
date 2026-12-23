"""Tests for the tokenizer, model gradients, KV cache and tools.

Run with:  python3 -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from noor.model import NoorLM
from noor.tokenizer import BPETokenizer
from noor.tools import parse_tool_call, run_tool, safe_calc, render_mem_block, format_number


class TestTokenizer(unittest.TestCase):
    def test_roundtrip_and_specials(self):
        text = "هلو <user>علي<assistant>هلا بيك!\n<end>\n" * 20 + "123+456=579\n" * 20
        tok = BPETokenizer.from_text(text, num_merges=60)
        ids = tok.encode("هلو <user>علي<assistant>12+3\n<end>")
        self.assertEqual(tok.decode(ids), "هلو <user>علي<assistant>12+3\n<end>")
        # special tokens are single tokens
        self.assertIn(tok.special_ids["<user>"], ids)
        self.assertIn(tok.special_ids["<end>"], ids)
        # digits are never merged: each digit is its own token
        digit_ids = tok.encode("12+3")
        self.assertEqual(tok.decode(digit_ids), "12+3")
        self.assertEqual(digit_ids[0], ord("1"))
        self.assertEqual(digit_ids[1], ord("2"))

    def test_save_load(self):
        import tempfile
        tok = BPETokenizer.from_text("مرحبا مرحبا هلو هلو هلو 123 123", num_merges=10)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "tok.json")
            tok.save(p)
            tok2 = BPETokenizer.load(p)
            self.assertEqual(tok.merges_list, tok2.merges_list)
            self.assertEqual(tok.encode("مرحبا 123 هلو"), tok2.encode("مرحبا 123 هلو"))


class TestGradients(unittest.TestCase):
    def _tiny_model(self):
        m = NoorLM(vocab_size=32, d_model=16, n_layers=2, n_heads=2, d_ff=32, max_seq=16, seed=3)
        m.params = {k: v.astype(np.float64) for k, v in m.params.items()}
        m.cos = m.cos.astype(np.float64)
        m.sin = m.sin.astype(np.float64)
        return m

    def test_numerical_gradient(self):
        m = self._tiny_model()
        rng = np.random.default_rng(0)
        B, T = 2, 7
        idx = rng.integers(0, 32, size=(B, T))
        tgt = rng.integers(0, 32, size=(B, T))
        mask = (rng.random((B, T)) > 0.3).astype(np.float64)

        _, loss, cache = m.forward(idx, targets=tgt, loss_mask=mask)
        grads = m.backward(cache)

        eps = 1e-5
        checked = 0
        max_rel = 0.0
        for name, p in m.params.items():
            # sample a few entries per parameter tensor
            flat = p.reshape(-1)
            positions = rng.choice(len(flat), size=min(3, len(flat)), replace=False)
            for pos in positions:
                old = flat[pos]
                flat[pos] = old + eps
                _, lp, _ = m.forward(idx, targets=tgt, loss_mask=mask)
                flat[pos] = old - eps
                _, lm, _ = m.forward(idx, targets=tgt, loss_mask=mask)
                flat[pos] = old
                num = (lp - lm) / (2 * eps)
                ana = grads[name].reshape(-1)[pos]
                denom = max(abs(num), abs(ana), 1e-8)
                rel = abs(num - ana) / denom
                max_rel = max(max_rel, rel)
                self.assertLess(rel, 2e-4, f"grad mismatch in {name}[{pos}]: num={num} ana={ana}")
                checked += 1
        self.assertGreater(checked, 30)

    def test_kv_cache_matches_forward(self):
        m = NoorLM(vocab_size=32, d_model=16, n_layers=2, n_heads=2, d_ff=32, max_seq=16, seed=5)
        rng = np.random.default_rng(1)
        ids = rng.integers(0, 32, size=(1, 9))
        logits, _, _ = m.forward(ids)
        kv = m.new_kv_cache()
        for t in range(ids.shape[1]):
            step_logits = m.forward_step(int(ids[0, t]), t, kv)
        ref = logits[0, -1]
        np.testing.assert_allclose(step_logits, ref, rtol=1e-4, atol=1e-4)


class TestTools(unittest.TestCase):
    def test_calc(self):
        self.assertEqual(safe_calc("12*7"), "84")
        self.assertEqual(safe_calc("(12+8)*3"), "60")
        self.assertEqual(safe_calc("15/4"), "3.75")
        self.assertEqual(safe_calc("2^10"), "1024")
        self.assertEqual(safe_calc("10-25"), "-15")
        self.assertEqual(safe_calc("1/0"), "خطأ")
        self.assertEqual(safe_calc("__import__('os')"), "خطأ")

    def test_format_number(self):
        self.assertEqual(format_number(84.0), "84")
        self.assertEqual(format_number(3.75), "3.75")
        self.assertEqual(format_number(2.5000), "2.5")

    def test_parse_and_run(self):
        self.assertEqual(parse_tool_call("x <tool>calc 2+3</tool>"), ("calc", "2+3"))
        mem = {}
        self.assertEqual(run_tool("calc", "6*7", mem), "42")
        self.assertEqual(run_tool("remember", "name=علي", mem), "تم حفظ الاسم: علي")
        self.assertEqual(mem["name"], "علي")
        self.assertEqual(render_mem_block(mem), "<mem>\nالاسم: علي\n</mem>\n")
        self.assertEqual(run_tool("remember", "likes=الشاي", mem), "تم حفظ: يحب الشاي")
        self.assertEqual(run_tool("forget", "name", mem), "تم مسح الاسم")
        self.assertNotIn("name", mem)
        self.assertEqual(run_tool("forget", "all", mem), "تم مسح كل الذاكرة")
        self.assertEqual(mem, {})


if __name__ == "__main__":
    unittest.main()
