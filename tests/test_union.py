"""CUDA_VISIBLE_DEVICES='' TRITON_INTERPRET=1 python -m unittest -v test_union"""

import importlib.util
from itertools import product
import os
import unittest


@unittest.skipUnless(os.getenv("QSA_COMPILE_SM90") == "1", "optional offline SM90 compilation")
class CompileTests(unittest.TestCase):
    def test_serving_guards(self):
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource, compile
        import qsa_service as service

        for g, tail in product((4, 8), (False, True)):
            for fn, types, constants in [
                (service._finite, ["*bf16", "*i32"], dict(BLOCK=4096)),
                (service._guard_mark, ["*i32", "*i64", "*i32" if tail else "constexpr",
                                       "*i32", "i32", "i32", "i32"], dict(G=g, TAIL=tail)),
            ]:
                sig = dict(zip(fn.arg_names, types + ["constexpr"] * len(constants), strict=True))
                if "bitmap" in sig and not tail:
                    constants["bitmap"] = None
                src = ASTSource(fn, signature=sig, constexprs=constants)
                self.assertTrue(compile(src, target=GPUTarget("cuda", 90, 32),
                                        options=dict(num_warps=4)).asm["cubin"])

    def test_bf16_sm90(self):
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource, compile
        import qsa_union as tu

        for rows, packed in product((2, 4, 8), (False, True)):
            ids = "*i16" if packed and rows <= 4 else "*i32"
            for kernel, types, constants, warps in [
                (tu._mark, ["*i32"] * 2 + ["i32"] * 2, dict(G=rows), 4),
                (tu._pack, ["*i32", ids, "*i32", "*i32"] + ["i32"] * 4, dict(G=rows, CHUNK=512), 4),
                (tu._attend, ["*bf16"] * 4 + [ids, "*i32", "*i32"] + ["i32"] * 3 + ["fp32"],
                 dict(G=rows, N=32, FULL_BLOCKS=False), rows // 2),
            ]:
                constants["PACKED"] = packed
                sig = dict(zip(kernel.arg_names, types + ["constexpr"] * len(constants), strict=True))
                if packed and "members" in sig:
                    sig["members"] = "constexpr"
                    constants["members"] = None
                attrs = {(i,): [["tt.divisibility", 16]] for i, t in enumerate(sig.values()) if t.startswith("*")}
                src = ASTSource(kernel, signature=sig, constexprs=constants, attrs=attrs)
                configs = [dict(num_warps=warps)]
                if kernel is tu._attend:
                    configs = [dict(num_warps=w, num_stages=2) for w in (warps, 2 * warps)]
                for options in configs:
                    cubin = compile(src, target=GPUTarget("cuda", 90, 32), options=options)
                    self.assertTrue(cubin.asm["cubin"])
                    print(rows, packed, kernel.__name__, options["num_warps"], "warps",
                          "shared bytes", cubin.metadata.shared)


@unittest.skipUnless(os.getenv("TRITON_INTERPRET") == "1" and importlib.util.find_spec("triton"),
                     "opt in to Triton's CPU interpreter")
class UnionTests(unittest.TestCase):
    def setUp(self):
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_service_launches_one_checked_bitmap(self):
        from unittest.mock import MagicMock, patch
        import torch
        import qsa_hier as hier
        import qsa_regroup as regroup
        import qsa_service as service

        n = 16384
        q, k, v = [torch.empty(n, h, 256, dtype=torch.bfloat16) for h in (16, 2, 2)]
        idx = torch.empty(n, 2051, dtype=torch.int32)
        cu = torch.tensor([0, n])
        for variant in ("packed", "g4_aligned", "v2", "w64", "w128"):
            guards = MagicMock()
            pack, attend = MagicMock(), MagicMock()
            pack3, attend3 = MagicMock(), MagicMock()
            search, ordered = MagicMock(), MagicMock()
            with patch.multiple(service, _guard_mark=guards, _finite=MagicMock(), launch=MagicMock(),
                                _pack=pack, _attend=attend), patch.multiple(
                                    hier, _pack3=pack3, _hier_attend=attend3), patch.multiple(
                                        regroup, _regroup=search, _pack_ordered=ordered):
                out = service.forward(q, k, v, n, idx, cu, 0.0625, variant=variant)
            self.assertEqual(out.shape, q.shape)
            guards[(n,)].assert_called_once()
            bitmap = guards[(n,)].call_args.args[2]
            tiles = (n - 2048) // 4
            if variant.startswith("w"):
                w = int(variant[1:])
                self.assertFalse(pack.mock_calls or attend.mock_calls or pack3.mock_calls)
                self.assertEqual(guards[(n,)].call_args.kwargs["G"], 1)
                search[((n - 2048) // w,)].assert_called_once()
                grouped = search[((n - 2048) // w,)].call_args
                self.assertEqual(grouped.kwargs["W"], w)
                self.assertEqual(grouped.args[0].data_ptr(), bitmap.data_ptr())
                ordered[(tiles,)].assert_called_once()
                self.assertIs(ordered[(tiles,)].call_args.args[1], grouped.args[1])
                attend3[(tiles, 2)].assert_called_once()
                self.assertIs(attend3[(tiles, 2)].call_args.kwargs["order"], grouped.args[1])
                continue
            self.assertFalse(search.mock_calls or ordered.mock_calls)
            if variant == "v2":
                self.assertFalse(pack.mock_calls or attend.mock_calls)
                pack, attend = pack3, attend3
            else:
                self.assertFalse(pack3.mock_calls or attend3.mock_calls)
            pack[(tiles,)].assert_called_once()
            self.assertIs(pack[(tiles,)].call_args.args[0], bitmap)
            attend[(tiles, 2)].assert_called_once()
            call = attend[(tiles, 2)].call_args
            self.assertEqual(call.kwargs["FULL_BLOCKS"], variant != "packed")
            self.assertEqual(call.args[3].data_ptr(), out[2048:].data_ptr())
            if variant == "v2":
                self.assertIs(pack[(tiles,)].call_args.args[3], call.args[6])
                self.assertTrue(call.kwargs["REMAT_Q_ADDR"] and call.kwargs["RELOAD_Q"])
                self.assertFalse(call.kwargs["PRIVATE_FIRST"])
        for variant in ("g4_aligned", "v2", "w64", "w128"):
            self.assertIsNone(service.forward(q, k, v, 4096, idx, cu, 0.0625, variant=variant))
            self.assertIsNone(service.forward(q, k, v, n, idx, torch.tensor([0, n, n * 2]), 0.0625, variant=variant))

    def inputs(self, first, count, kind):
        import torch

        n = first + count
        q = torch.randn(count, 16, 256, dtype=torch.float16)
        k, v = (torch.randn(n, 2, 256, dtype=q.dtype) for _ in range(2))
        idx = torch.full((count, 2051), -1, dtype=torch.int32)
        for i, row in enumerate(idx):
            visible = first + i + 1
            if kind == "shared":
                blocks = torch.tensor(([7, 42] if i == 0 else [42, 90]) + list(range(100, 610)))
            elif kind == "separate":
                blocks = 512 * (i % 4) + torch.randperm(512)
            elif kind == "max_id":
                blocks = visible // 4 - 1 - torch.arange(512)
            else:
                blocks = torch.randperm(visible // 4)[:512]
            row[:2048] = (blocks[:, None] * 4 + torch.arange(4)).flatten()
            row[2048:2048 + visible % 4] = torch.arange(visible - visible % 4, visible)
        return q, k, v, torch.full_like(q, float("nan")), idx

    def test_full_blocks(self):
        import torch
        from qsa_union import UnionTail

        for n in (16383, 16384):
            args = self.inputs(n - 5, 5, "max_id")
            plan = UnionTail(*args, 0.0625, 4, packed=True)
            if n % 4:
                with self.assertRaisesRegex(ValueError, "divisible"):
                    plan.attend(full_blocks=True)
                continue
            plan.run()
            expected = plan.out.clone()
            plan.out.fill_(float("nan"))
            plan.attend(full_blocks=True)
            self.assertTrue(torch.isfinite(expected).all())
            self.assertTrue(torch.equal(plan.out.view(torch.int16), expected.view(torch.int16)))

    def test_serving_guards(self):
        import torch
        from qsa_service import _finite, _guard_mark
        from qsa_union import _mark, workspace

        bad = torch.zeros(1, dtype=torch.int32)
        data = torch.ones(4096, dtype=torch.float16)
        _finite[(1,)](data, bad, BLOCK=4096)
        self.assertEqual(bad.item(), 0)
        for val in (float("inf"), float("nan")):
            data[-1] = val
            _finite[(1,)](data, bad.zero_(), BLOCK=4096)
            self.assertEqual(bad.item(), 1)
        cols = torch.arange(2051, dtype=torch.int32)
        idx = torch.cat([torch.where(cols <= torch.arange(2048)[:, None], cols, -1),
                         self.inputs(2048, 8, "random")[-1]])
        cu = torch.tensor([0, len(idx), 2 * len(idx)])
        for g in (4, 8):
            bitmap = workspace(idx[2048:], len(idx), g, True)[0]
            ref = torch.zeros_like(bitmap)
            _mark[(8,)](idx[2048:], ref, 2048, ref.shape[1], G=g, PACKED=True)
            _guard_mark[(len(idx),)](idx, cu, bitmap, bad.zero_(), 1, len(idx), bitmap.shape[1],
                                    G=g, TAIL=True)
            self.assertEqual(bad.item(), 0)
            self.assertTrue(torch.equal(bitmap, ref))
        cu[1] -= 1
        idx[12, 12] = 13
        idx[2048, 2048] = -1
        idx[2049, :4] = idx[2049, 4:8]
        _guard_mark[(len(idx),)](idx, cu, bitmap.zero_(), bad.zero_(), 0, len(idx),
                                bitmap.shape[1], G=8, TAIL=True)
        self.assertEqual(bad.item(), 2 | 4 | 8 | 16)
        idx[2049, :4] = 2**30
        _guard_mark[(len(idx),)](idx, cu, bitmap.zero_(), bad.zero_(), 0, len(idx),
                                bitmap.shape[1], G=8, TAIL=True)
        self.assertEqual(bad.item(), 2 | 4 | 8 | 16)

    def check_membership(self, plan):
        self.assertFalse(plan.bitmap.any())
        for tile, rows in enumerate(plan.indices.split(plan.rows)):
            expected = {}
            for r, row in enumerate(rows.tolist()):
                for p in row:
                    if p >= 0:
                        expected[p // 4] = expected.get(p // 4, 0) | (1 << (4 * r + p % 4))
            size = int(plan.sizes[tile])
            ids = plan.ids[tile, :size].tolist()
            if plan.packed:
                words = [x & 0xffff if plan.rows <= 4 else x for x in ids]
                self.assertEqual([x >> plan.rows for x in words], sorted(expected))
                for r, row in enumerate(rows.tolist()):
                    last = plan.first + tile * plan.rows + r
                    tokens = [4 * (x >> plan.rows) + j for x in words if x & (1 << r) for j in range(4)]
                    self.assertEqual([p for p in tokens if p <= last], sorted(p for p in row if p >= 0))
            else:
                self.assertEqual(ids, sorted(expected))
                self.assertEqual([mask & 0xffffffff for mask in plan.members[tile, :size].tolist()],
                                 [expected[b] for b in sorted(expected)])

    def test_membership_and_attention(self):
        import torch
        from qsa_union import UnionTail
        from qsa_union_probe import fp32_reference

        for first, count, kind in [(2048, 3, "random"), (3000, 8, "shared"),
                                   (4096, 9, "random"), (8192, 8, "separate"),
                                   (16380, 4, "max_id")]:
            inputs = self.inputs(first, count, kind)
            q, k, v, out, idx = inputs
            ref = fp32_reference(q, k, v, idx, 0.0625)
            for rows in (2, 4, 8):
                with self.subTest(first=first, rows=rows):
                    out.fill_(float("nan"))
                    plan = UnionTail(*inputs, 0.0625, rows)
                    plan.build()
                    self.check_membership(plan)
                    plan.run()
                    self.check_membership(plan)
                    torch.testing.assert_close(out.float(), ref, rtol=0, atol=0.002)
                    control = out.clone()
                    out.fill_(float("nan"))
                    packed = UnionTail(*inputs, 0.0625, rows, packed=True)
                    packed.build()
                    self.check_membership(packed)
                    packed.run()
                    self.check_membership(packed)
                    self.assertTrue(torch.equal(control.view(torch.int16), out.view(torch.int16)))
                    self.assertLess(packed.workspace_bytes, plan.workspace_bytes)
                    print(kind, first, rows, "blocks", plan.sizes.tolist(),
                          "max_abs", (out.float() - ref).abs().max().item())

    def test_workspace_sizes(self):
        import torch
        from qsa_union import workspace

        for n, g in product((4096, 16384), (2, 4, 8)):
            indices = torch.empty((n - 2048, 2051), dtype=torch.int32, device="meta")
            sizes = [sum(t.nbytes for t in workspace(indices, n, g, p) if t is not None)
                     for p in (False, True)]
            print("workspace bytes", n, g, *sizes)
            self.assertLess(sizes[1], sizes[0])
            if (n, g) == (16384, 8):
                self.assertEqual(sizes[0] - sizes[1], 49 * 1024**2)

    def test_refuse_invalid_inputs(self):
        from qsa_union import UnionTail

        for invalid in ("duplicate", "future", "tail", "hole", "nan"):
            inputs = self.inputs(3000, 8, "shared")
            idx = inputs[-1]
            if invalid == "duplicate":
                idx[0, :4] = idx[0, 4:8]
            elif invalid == "future":
                idx[0, :4] += 3000
            elif invalid == "tail":
                idx[1, 2048] = -1
            elif invalid == "hole":
                idx[0, 2] = -1
            else:
                inputs[2][-1, 0, 0] = float("nan")
            for packed in (False, True):
                with self.subTest(invalid=invalid, packed=packed), self.assertRaises(ValueError):
                    UnionTail(*inputs, 0.0625, 8, packed=packed)
