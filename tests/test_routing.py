import unittest

import numpy as np
import torch
from zonos3 import config, reference

from inference.asr_engine import route
from pruning.export_checkpoint import cut
from pruning.selection import LEVELS, allocate, select


class Routing(unittest.TestCase):
    def test_slicing(self):
        torch.manual_seed(38)
        cfg = config.ModelConfig()
        x = torch.randn(12, 2560)
        raw = torch.randn(12, 896)
        bias = torch.randn(256)
        stats = np.random.default_rng(11).random((47, 256, 5))
        for k in LEVELS:
            masks = [select(stats, k, m) for m in ("mass", "random", "drop", "weighted", "frequency", "norm")]
            masks.append(allocate(stats[:, :, 1], 47 * k))
            for mask in masks:
                self.assertEqual(mask.sum(), 47 * k)
                keep = torch.from_numpy(mask[0])
                ids = keep.nonzero().view(-1)
                s, i, _ = route(raw, x, bias, keep)
                a, j = reference.route(
                    cut("l1.ffn_in", raw.T, [ids]).T, x, cut("l1.router_bias", bias, [ids]), cfg
                )
                torch.testing.assert_close(a, s)
                torch.testing.assert_close(ids[j], i)

    def test_bias(self):
        bias = torch.zeros(256)
        bias[20] = -100
        a = torch.zeros(1, 896)
        a[0, 660] = -2
        p, i, _ = route(a, torch.ones(1, 2560), bias)
        self.assertEqual(int(i[0, 0]), 20)
        self.assertLess(float(p[0, 0]), 0.03)

    def test_export(self):
        ids = [torch.arange(i % 16 + 8) for i in range(47)]
        for i in range(1, 48):
            for k, dtype in [
                ("packed", torch.uint8),
                ("block_scale", torch.float8_e4m3fn),
                ("global_scale", torch.float32),
            ]:
                x = torch.randn(256, 12).to(dtype)
                z = cut(f"l{i}.w2.{k}", x, ids)
                self.assertTrue(torch.equal(z.view(torch.uint8), x[: len(ids[i - 1])].view(torch.uint8)))
