"""CPU checks and optional CUDA tests. No private captures or weights required."""
import os
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from qsa_pageweaver import counts, diagnostics, layout, load_masks, regroup, simulate


class PageWeaverTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("QSA_HIER_CUDA") == "1", "opt in to CUDA")
    def test_fused_order_and_pack(self):
        import torch
        from qsa_regroup import _pack_ordered, _regroup, regroup_pack

        rng = random.Random(42)
        # End one window with four disjoint 513-block rows: 2052 live
        # entries including a 1026-element private bucket on either side.
        mask = (1 << 513) - 1
        rows = [0] * 60 + [mask << (i * 513) for i in range(4)]
        rows += [mask << (4096 - 513)] * 64
        rows += [(1 << 4095) | (1 << (31 + i % 19)) for i in range(64)]
        rows += [sum(1 << j for j in rng.sample(range(4096), 512 + i % 2)) for i in range(64)]
        buf = bytearray().join(row.to_bytes(512, "little") for row in rows)
        n, cap = len(rows), 2052
        with torch.cuda.stream(torch.cuda.Stream()):
            bits = torch.frombuffer(buf, dtype=torch.int32).view(n, 128).cuda()
            order = bits.new_empty(n)
            sizes = bits.new_empty(n // 4)
            pairs = torch.empty_like(sizes)
            ids = bits.new_zeros((n // 4, cap), dtype=torch.int16)
            _regroup[(n // 64,)](bits, order, W=64, num_warps=8, num_stages=1)
            _pack_ordered[(n // 4,)](bits, order, ids, sizes, pairs, cap, num_warps=4, num_stages=2)
            actual = [torch.zeros_like(x) for x in (order, ids, sizes, pairs)]
            regroup_pack(bits, *actual)
            self.assertEqual(actual[0].tolist(), regroup(rows, 64, 4))
            self.assertEqual(actual[2][15].item(), cap)
            self.assertEqual(actual[3][15].item(), 1026)
            for x, y in zip(actual, (order, ids, sizes, pairs)):
                self.assertTrue(torch.equal(x, y))
            with self.assertRaisesRegex(ValueError, "workspace"):
                regroup_pack(bits, order, ids[:, :-1], sizes, pairs)

    @unittest.skipUnless(os.getenv("QSA_HIER_CUDA") == "1", "opt in to CUDA")
    def test_gpu_orders(self):
        import torch
        from qsa_regroup import _regroup

        # Ties, distant matches and bit 31 set (including bit 4095).
        rows = [0] * 128 + [(1 << 4095) | (1 << (i % 19 + 31)) for i in range(128)]
        buf = bytearray().join(row.to_bytes(512, "little") for row in rows)
        words = torch.frombuffer(buf, dtype=torch.int32).cuda()
        order = torch.empty(len(rows), device="cuda", dtype=torch.int32)
        for w in (64, 128):
            _regroup[(len(rows) // w,)](words, order, W=w, num_warps=w // 8, num_stages=1)
            self.assertEqual(order.tolist(), regroup(rows, w, 4))

    def test_greedy_against_sets(self):
        rng = random.Random(42)
        sets = [set(rng.sample(range(24), 8)) for _ in range(32)]
        masks = [sum(1 << i for i in row) for row in sets]
        for group in (4, 8):
            order = regroup(masks, 16, group)
            self.assertEqual(sorted(order), list(range(32)))
            for t, row in enumerate(order):
                if t % 16 == 0:
                    available = set(range(t, t + 16))
                if t % group == 0:
                    selected = set()
                    expected = min(available)
                else:
                    expected = min(available, key=lambda j: (len(sets[j] - selected), j))
                self.assertEqual(row, expected)
                available.remove(row)
                selected.update(sets[row])
        self.assertEqual(regroup([1] * 16, 8, 8), list(range(16)))

    def test_private_balance_padding_and_g8(self):
        shared = (1 << 512) - 1
        a = shared | (31 << 512)
        b = shared | (511 << 520)
        masks = [a, shared, b, shared] * 2
        stats = counts(*layout(masks, range(8)))
        self.assertEqual(stats["private_rounds"], 2)
        self.assertEqual(stats["kv_tokens"], 2 * 526 * 4)
        self.assertEqual(stats["ideal_g8_kv_tokens"], 526 * 4)
        self.assertEqual(stats["kv_slots"], 2 * 66 * 32)
        self.assertEqual(stats["invalid"], 2 * (65 * 128 + 64 - 8198))
        with self.assertRaises(ValueError):
            layout(masks, [0] * 8)

    def test_interleaved(self):
        a = (1 << 513) - 1
        masks = [a, a << 513] * 8
        ref = layout(masks, range(16))
        result = dict(simulate(masks, [16], ref))
        for group in (4, 8):
            test = result[f"W16-G{group}-V2"]
            self.assertEqual(test["kv_tokens_saved_pct"], 50)
            self.assertGreater(test["invalid_saved_pct"], 90)
            self.assertEqual(test["valid"], result["V2"]["valid"])
        with self.assertRaisesRegex(ValueError, "differ"):
            list(simulate(masks, [16], ([1] * 4, ref[1], None)))

    def test_capture_tail(self):
        import torch
        from safetensors.torch import save_file

        n = 4096
        positions = torch.arange(n)[:, None]
        tokens = torch.arange(2051, dtype=torch.int32)
        indices = torch.where(tokens <= positions, tokens, -1)
        last = ((positions + 1) // 4) * 4 + torch.arange(3)
        indices[2048:, 2048:] = torch.where(last <= positions, last, -1)[2048:]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.safetensors"
            data = dict(cu=torch.tensor([0, n]), indices=indices)
            save_file(data, path)
            masks = load_masks(path)
            self.assertEqual([row.bit_count() for row in masks[:4]], [513, 513, 513, 512])
            self.assertEqual(masks[-2].bit_length(), 1024)
            stats = counts(*layout(masks, range(len(masks))))
            self.assertEqual(stats["valid"], int((indices[2048:] >= 0).sum()))
            self.assertEqual(stats["kv_tokens"], 512 * 513 * 4)
            info = diagnostics(masks)
            self.assertEqual(set(info["overlap_pct_by_lag"].values()), {100.0})
            self.assertEqual(info["best_pair_cells_saved"], 0)
            indices[2048, 2048] = -1
            save_file(data, path)
            with self.assertRaisesRegex(ValueError, "residual"):
                load_masks(path)


if __name__ == "__main__":
    unittest.main()
