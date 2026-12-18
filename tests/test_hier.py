"""Opt-in CPU interpreter, CUDA correctness and offline SM90 compilation."""
import os
import unittest
from unittest.mock import patch


class ScheduleTests(unittest.TestCase):
    def test_v2_arms(self):
        from unittest.mock import Mock
        from qsa_hier_probe import _v2_arms
        from report import V2_ORDER

        g4, hier, zero = Mock(), Mock(), Mock()
        attention, full, refs = _v2_arms(g4, hier, zero)
        self.assertEqual(tuple(attention), V2_ORDER)
        self.assertEqual(tuple(full), ("g4_aligned", "v1", "v2"))
        self.assertEqual(refs, {"v1_zero": "g4_same", "v2_zero": "g4_same", "v2": "v1"})
        attention["g4_same"]()
        hier.attend.assert_called_once_with(columns=None, full_blocks=True)
        for name in ("v1", "v2"):
            options = dict(private_first=False, reload_q=True, full_blocks=True)
            if name == "v2":
                options["remat_q_addr"] = True
            attention[name + "_zero"]()
            zero.attend.assert_called_with(**options)
            attention[name]()
            hier.attend.assert_called_with(**options)
            full[name]()
            hier.run.assert_called_with(**options)
        zero.run.assert_not_called()
        full["g4_aligned"]()
        g4.run.assert_called_once_with(full_blocks=True)

    def test_adaptive_counts(self):
        from types import SimpleNamespace
        import torch
        from qsa_adaptive_probe import work

        # G8 pads nine blocks to two steps. The G4 suffix has one private round.
        early = SimpleNamespace(rows=8, sizes=torch.tensor([9]))
        late = SimpleNamespace(rows=4, sizes=torch.tensor([10, 8]), pairs=torch.tensor([5, 3]))
        plan = SimpleNamespace(parts=[("g8", early, {}), ("s16_fused", late, {})])
        self.assertEqual(work(plan), dict(kv_slots=160, score_cells=512 + 384 - 64))

    def test_adaptive_16k_views(self):
        from qsa_adaptive import AdaptiveTail, SCHEDULES, UNIFORM

        rows, kv = range(2048, 16384), range(16384)
        with patch("qsa_union.UnionTail") as packed, patch("qsa_hier.HierarchicalTail") as hier:
            packed.return_value.workspace_bytes = 1
            hier.return_value.workspace_bytes = 2
            for name, (first, end) in SCHEDULES.items():
                with self.subTest(name=name):
                    packed.reset_mock()
                    hier.reset_mock()
                    plan = AdaptiveTail(rows, kv, kv, rows, rows, 0.0625, schedule=name)
                    plan.run()
                    self.assertEqual(len(plan.parts), 1 if name in UNIFORM else 2)
                    front = (rows[:end-2048], kv[:end], kv[:end], rows[:end-2048], rows[:end-2048], 0.0625)
                    if first == "s16_fused":
                        self.assertEqual(hier.call_args_list[0].args, front)
                        self.assertTrue(hier.call_args_list[0].kwargs["fused_scan"])
                        packed.assert_not_called()
                    else:
                        packed.assert_called_once_with(*front, int(first[1]), packed=True)
                        packed.return_value.run.assert_called_once_with()
                    if end < 16384:
                        suffix = range(end, 16384)
                        hier.assert_called_with(suffix, kv, kv, suffix, suffix, 0.0625, fused_scan=True)
                        hier.return_value.run.assert_called_with(columns=16, private_first=False)
            with self.assertRaisesRegex(ValueError, "16K"):
                AdaptiveTail(rows[:2048], kv[:4096], kv[:4096], rows[:2048], rows[:2048], 0.0625)
            with self.assertRaisesRegex(ValueError, "schedule"):
                AdaptiveTail(rows, kv, kv, rows, rows, 0.0625, schedule="g8_6k")

    def test_private_rounding(self):
        from qsa_hier_probe import work

        # Five pairs produce one 16-column round, not a padded 32-column round.
        p16 = work([13, 8], [5, 0], 16)
        self.assertEqual((p16["private_steps"], p16["middle_steps"]), (1, 2))
        self.assertAlmostEqual(p16["saved_fraction"], 1 / 6)
        self.assertEqual(work([13], [5], 32)["saved_fraction"], 0)
        self.assertEqual(work([16], [8], 32)["saved_fraction"], 0.5)
        with self.assertRaises(ValueError):
            work([13], [7], 16)


@unittest.skipUnless(os.getenv("QSA_COMPILE_SM90") == "1", "offline SM90 check")
class CompileTests(unittest.TestCase):
    def test_regroup_pack(self):
        from qsa_regroup import compile_regroup_pack
        self.assertTrue(compile_regroup_pack(90).startswith(b"\x7fELF"))

    def test_regroup(self):
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource, compile
        from qsa_hier import _hier_attend
        from qsa_regroup import _regroup, _pack_ordered

        for fn, types, const, warps in (
            (_regroup, ["*i32", "*i32"], dict(W=64), 8),
            (_regroup, ["*i32", "*i32"], dict(W=128), 16),
            (_pack_ordered, ["*i32", "*i32", "*i16", "*i32", "*i32", "i32"], {}, 4),
            (_hier_attend, ["*bf16"] * 4 + ["*i16", "*i32", "*i32", "i32", "i32",
                                           "i32", "fp32", "*i32"],
             dict(NP=16, PRIVATE_FIRST=False, RELOAD_Q=True, FULL_BLOCKS=True, REMAT_Q_ADDR=True), 2),
        ):
            args = iter(types)
            sig = {name: "constexpr" if name in const else next(args) for name in fn.arg_names}
            attrs = {(i,): [["tt.divisibility", 16]] for i, t in enumerate(sig.values())
                     if t.startswith("*") or i in (8, 9)}
            src = ASTSource(fn, signature=sig, constexprs=const, attrs=attrs)
            obj = compile(src, target=GPUTarget("cuda", 90, 32),
                          options=dict(num_warps=warps, num_stages=1 if fn is _regroup else 2))
            self.assertTrue(obj.asm["cubin"])

    @staticmethod
    def reload_stats(sass):
        """Apply the NCU register-distance check to Triton's labelled SM90 SASS."""
        import re
        from statistics import median
        from hier_ncu import Instruction, first_uses

        labels, code, loops = {}, [], []
        for line in sass.splitlines():
            if line.strip().startswith("LBB"):
                labels[line.strip().rstrip(":")] = len(code)
            elif "\t" in line:
                text = re.sub(r"^@!?\w+\s+", "", line.split("\t")[-1].strip().rstrip(";"))
                op = text.split()[0].split(".")[0]
                code.append(Instruction(len(code), op, text, 1, {}))
                if op != "BRA" or text.split()[-1] not in labels:
                    continue
                loop = code[labels[text.split()[-1]]:]
                mma = [j for j, ins in enumerate(loop) if ins.op == "HMMA"]
                if not mma:
                    continue
                uses = first_uses(loop)
                cut = mma[len(mma) // 2 - 1]
                loops.append(dict(hmma=len(mma), inst=len(loop), near=sum(g <= 1 for g, _ in uses),
                                  gap3=sum(g <= 3 for g, _ in uses), gap7=sum(g <= 7 for g, _ in uses),
                                  near_qk=sum(g <= 1 and j <= cut for g, j in uses),
                                  qk=median(g for g, j in uses if j <= cut),
                                  pv=median(g for g, j in uses if j > cut),
                                  local=sum(x.op in ("LDL", "STL") for x in loop)))
        return loops

    def test_bf16(self):
        import re
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource, compile
        from qsa_hier import _pack3, _hier_attend

        variants = [(_pack3, ["*i32", "*i16", "*i32", "*i32", "i32", "i32"],
                     dict(FUSED_SCAN=fused), 4, 2) for fused in (False, True)]
        types = ["*bf16"] * 4 + ["*i16", "*i32", "*i32", "i32", "i32", "i32", "fp32"]
        for n, first in ((16, True), (16, False), (32, True)):
            configs = [(2, 2), (4, 2), (2, 1), (2, 3)] if n == 16 else [(2, 2)]
            for warps, stages in configs:
                config = dict(NP=n, PRIVATE_FIRST=first, RELOAD_Q=False, FULL_BLOCKS=False,
                              REMAT_Q_ADDR=False)
                variants.append((_hier_attend, types, config, warps, stages))
        for reload, full, remat in ((True, False, False), (False, True, False),
                                    (True, True, False), (True, True, True)):
            config = dict(NP=16, PRIVATE_FIRST=False, RELOAD_Q=reload, FULL_BLOCKS=full,
                          REMAT_Q_ADDR=remat)
            variants.append((_hier_attend, types, config, 2, 2))
        for fn, args, const, warps, stages in variants:
            if fn is _hier_attend:
                const = dict(const, order=None)
            sig = dict(zip(fn.arg_names, args + ["constexpr"] * len(const), strict=True))
            attrs = {(i,): [["tt.divisibility", 16]] for i, t in enumerate(args) if t.startswith("*")}
            if fn is _hier_attend:
                # 16K specialization: total and length are multiples of 16; cap=2052 isn't.
                attrs.update({(i,): [["tt.divisibility", 16]] for i in (8, 9)})
            src = ASTSource(fn, signature=sig, constexprs=const, attrs=attrs)
            obj = compile(src, target=GPUTarget("cuda", 90, 32),
                          options=dict(num_warps=warps, num_stages=stages))
            self.assertTrue(obj.asm["cubin"])
            print(fn.__name__, const, warps, stages, "shared bytes", obj.metadata.shared, flush=True)
            if (os.getenv("QSA_CHECK_RELOAD_SASS") == "1" and fn is _hier_attend
                    and not const["PRIVATE_FIRST"] and warps == stages == 2):
                loops = self.reload_stats(obj.asm["sass"])
                print("S16 reload", const["RELOAD_Q"], loops, flush=True)
                self.assertEqual([s["hmma"] for s in loops], [128, 64])
                if not const["RELOAD_Q"] and not const["FULL_BLOCKS"]:
                    baseline = loops[0]["near"], obj.metadata.shared
                elif const["RELOAD_Q"]:
                    self.assertLess(loops[0]["near"], baseline[0])
                    self.assertLessEqual(obj.metadata.shared, baseline[1])
                    self.assertFalse(any(s["local"] for s in loops))
                    if const["FULL_BLOCKS"]:
                        sass = obj.asm["sass"]
                        self.assertEqual(sass.count("LDG.E.128"), 32)
                        addresses = re.findall(r"ld\.global\.v4\.b32[^\n]*?\[\s*(%rd\d+)", obj.asm["ptx"])
                        self.assertEqual(len(addresses), 32)
                        shared = len(set(addresses[:16]) & set(addresses[16:]))
                        print("Q addresses reused", shared, "static LDL/STL",
                              sass.count("LDL"), sass.count("STL"), flush=True)
                        if not const["REMAT_Q_ADDR"]:
                            v1 = loops[0]
                        else:
                            self.assertEqual(shared, 0)
                            self.assertLess(loops[0]["gap3"], v1["gap3"])
                            self.assertLess(loops[0]["gap7"], v1["gap7"])


@unittest.skipUnless(os.getenv("TRITON_INTERPRET") == "1" or os.getenv("QSA_HIER_CUDA") == "1",
                     "opt in to FP16 interpreter or BF16 CUDA")
class HierTests(unittest.TestCase):
    def test_zero_private_control(self):
        import torch
        from copy import copy
        from qsa_hier import HierarchicalTail
        from test_union import UnionTests

        torch.set_num_threads(1)
        torch.manual_seed(42)
        inputs = UnionTests().inputs(16380, 4, "random")
        if os.getenv("QSA_HIER_CUDA") == "1":
            inputs = [x.to("cuda", dtype=torch.bfloat16 if x.is_floating_point() else x.dtype)
                      for x in inputs]
        plan = HierarchicalTail(*inputs, 0.0625, fused_scan=True)
        plan.run(columns=None, full_blocks=True)
        self.assertGreaterEqual(plan.pairs[0].item(), 4)
        expected = plan.out.clone()
        zero = copy(plan)
        zero.pairs = torch.zeros_like(plan.pairs)
        for reload_q in (False, True):
            zero.out.fill_(float("nan"))
            zero.attend(private_first=False, reload_q=reload_q)
            self.assertTrue(torch.equal(zero.out.view(torch.int16), expected.view(torch.int16)))
        for remat in (False, True):
            zero.out.fill_(float("nan"))
            zero.attend(private_first=False, reload_q=True, full_blocks=True, remat_q_addr=remat)
            self.assertTrue(torch.equal(zero.out.view(torch.int16), expected.view(torch.int16)))
        self.assertGreaterEqual(plan.pairs[0].item(), 4)
        for opts in ({}, {"full_blocks": True}, {"reload_q": True}):
            with self.assertRaisesRegex(ValueError, "V2"):
                plan.attend(private_first=False, remat_q_addr=True, **opts)
        for opts in ({"private_first": True}, {"private_first": False, "columns": 32},
                     {"columns": None}):
            with self.assertRaisesRegex(ValueError, "shared-first"):
                plan.attend(reload_q=True, full_blocks=True, remat_q_addr=True, **opts)

    def test_adaptive_boundaries(self):
        import torch
        import qsa_adaptive as adaptive
        from qsa_adaptive_probe import check_segment
        from qsa_union_probe import fp32_reference
        from test_union import UnionTests

        torch.manual_seed(42)
        torch.set_num_threads(1)
        cuda = os.getenv("QSA_HIER_CUDA") == "1"
        for split in adaptive.SPLITS:
            # Restrict interpreter work to one G8 tile on either side, keeping
            # absolute token IDs and all preceding K/V, including the causal tail.
            inputs = UnionTests().inputs(split - 8, 16, "random")
            if cuda:
                inputs = [x.to("cuda", dtype=torch.bfloat16 if x.is_floating_point()
                               else x.dtype) for x in inputs]
            q, k, v, out, idx = inputs
            target = fp32_reference(q, k, v, idx, 0.0625)
            schedules = {name: (name, split + 8) for name in adaptive.UNIFORM}
            schedules.update({name: spec for name, spec in adaptive.SCHEDULES.items() if spec[1] == split})
            with patch.object(adaptive, "PREFIX", split - 8), patch.object(
                    adaptive, "LENGTH", split + 8), patch.object(adaptive, "SCHEDULES", schedules):
                controls = {}
                for name in schedules:
                    with self.subTest(split=split, schedule=name):
                        plan = adaptive.AdaptiveTail(*inputs, 0.0625, schedule=name)
                        out.fill_(float("nan"))
                        plan.run()
                        plan.check_reset()
                        torch.testing.assert_close(out.float(), target, rtol=0, atol=0.02 if cuda else 0.002)
                        if name in adaptive.UNIFORM:
                            controls[name] = (plan.parts[0][1], out.clone())
                        else:
                            for kind, part, _ in plan.parts:
                                check_segment(part, *controls[kind])

    def test_tail(self):
        import torch
        from qsa_hier import HierarchicalTail
        from qsa_union_probe import fp32_reference
        from test_union import UnionTests

        torch.manual_seed(42)
        torch.set_num_threads(1)
        cuda = os.getenv("QSA_HIER_CUDA") == "1"
        for first, n, mode in [(3000, 4, "shared"), (8192, 4, "separate"),
                               (16380, 4, "random"), (3998, 7, "random"),
                               (16380, 4, "max_id"), (8192, 4, "asymmetric"),
                               (16377, 7, "random")]:
            with self.subTest(first=first, n=n, mode=mode):
                inputs = UnionTests().inputs(first, n, mode)
                if mode == "asymmetric":
                    # Left selects 0..1023, right selects 517..1028: only five
                    # private blocks on the right, plus the causal last block.
                    for row, start in zip(inputs[-1], (0, 512, 517, 517)):
                        row[:2048] = 4 * start + torch.arange(2048)
                if cuda:
                    inputs = [x.to("cuda", dtype=torch.bfloat16 if x.is_floating_point()
                                   else x.dtype) for x in inputs]
                q, k, v, out, idx = inputs
                plan = HierarchicalTail(*inputs, 0.0625)
                fused = HierarchicalTail(*inputs, 0.0625, fused_scan=True)
                fused.build()
                self.assertFalse(fused.bitmap.any())
                ref = fp32_reference(q, k, v, idx, 0.0625)
                for columns, private_first in ((16, True), (16, False), (32, True)):
                    out.fill_(float("nan"))
                    plan.run(columns=columns, private_first=private_first)
                    self.assertFalse(plan.bitmap.any())
                    self.assertTrue(torch.equal(fused.sizes, plan.sizes))
                    self.assertTrue(torch.equal(fused.pairs, plan.pairs))
                    for tile, rows in enumerate(idx.split(4)):
                        expected = {}
                        for r, row in enumerate(rows.tolist()):
                            for token in row:
                                if token >= 0:
                                    b = token // 4
                                    expected[b] = expected.get(b, 0) | (1 << r)
                        groups = [[], [], []]
                        for b, bits in sorted(expected.items()):
                            group = 0 if bits < 4 else (1 if bits & 3 else 2)
                            groups[group].append((b << 4) | bits)
                        size = int(plan.sizes[tile])
                        self.assertTrue(torch.equal(fused.ids[tile, :size], plan.ids[tile, :size]))
                        self.assertEqual(size, len(expected))
                        self.assertEqual(int(plan.pairs[tile]), min(len(groups[0]), len(groups[2])))
                        self.assertEqual([x & 0xffff for x in plan.ids[tile, :size].tolist()],
                                         groups[0] + groups[1] + groups[2])
                    torch.testing.assert_close(out.float(), ref, rtol=0, atol=0.02 if cuda else 0.002)
                    print(mode, columns, private_first, plan.pairs.tolist(),
                          (out.float() - ref).abs().max().item(), flush=True)
                    if not private_first:
                        expected_s16 = out.clone()
                        out.fill_(float("nan"))
                        fused.attend(private_first=False, reload_q=True)
                        self.assertTrue(torch.equal(out.view(torch.int16), expected_s16.view(torch.int16)))
                        if len(k) % 4:
                            with self.assertRaisesRegex(ValueError, "divisible"):
                                fused.attend(private_first=False, full_blocks=True)
                            with self.assertRaisesRegex(ValueError, "divisible"):
                                fused.attend(private_first=False, full_blocks=True, reload_q=True,
                                             remat_q_addr=True)
                        else:
                            for reload_q in (False, True):
                                out.fill_(float("nan"))
                                fused.attend(private_first=False, reload_q=reload_q, full_blocks=True)
                                self.assertTrue(torch.equal(out.view(torch.int16), expected_s16.view(torch.int16)))
                            out.fill_(float("nan"))
                            fused.run(private_first=False, reload_q=True, full_blocks=True,
                                      remat_q_addr=True)
                            self.assertTrue(torch.equal(out.view(torch.int16), expected_s16.view(torch.int16)))
                with self.assertRaises(ValueError):
                    plan.attend(columns=8)
                with self.assertRaisesRegex(ValueError, "shared-first"):
                    plan.attend(reload_q=True)


if __name__ == "__main__":
    unittest.main()
