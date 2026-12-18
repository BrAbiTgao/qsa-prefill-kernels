"""CPU-only tests. The optional torch test uses the real SGLang pool helpers."""
import ast
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gdn_probe import CASES, build_probe, check
import report
from qsa_probe import make_indices, SOURCE_SHA
import qsa_hybrid
import qsa_lab
from serving import METRICS, commands, ncu_command, parse, resolved_backend, validate
from sources import LOCK, ROOT, check_snapshot, sha256

UP = ROOT / "upstream"
HELPERS = UP / "sglang/python/sglang/srt/layers/attention/linear/kernels/state_pool_io.py"


class Protocol(unittest.TestCase):
    def test_three_way_order_is_balanced(self):
        orders = [qsa_lab.service_order(i) for i in range(6)]
        self.assertEqual(len(set(orders)), 6)
        for order in orders:
            self.assertEqual(sorted(order), [0, 1, 2])
        for i in (0, 2, 4):
            self.assertEqual(orders[i], orders[i + 1][::-1])

    def test_v2_service_order_is_balanced(self):
        orders = [qsa_lab.service_order(i, v2=True) for i in range(4)]
        for order in [*orders, *zip(*orders)]:
            self.assertEqual(tuple(qsa_hybrid.SERVICE_VARIANTS[i] for i in sorted(order)),
                             qsa_hybrid.V2_ARMS)
        self.assertEqual(len({p for order in orders for p in zip(order, order[1:])}), 12)
        for i in (0, 2):
            self.assertEqual(orders[i], orders[i + 1][::-1])

    def test_v2_service_probes(self):
        self.check_service_probes(qsa_hybrid.V2_ARMS, v2=True)

    def test_w64_service_probes(self):
        orders = [qsa_lab.service_order(i, w64=True) for i in range(12)]
        self.assertEqual(orders[:6], orders[6:])
        self.assertEqual(len(set(orders)), 6)
        for order in orders:
            self.assertEqual(tuple(qsa_hybrid.SERVICE_VARIANTS[i] for i in sorted(order)),
                             qsa_hybrid.W64_ARMS)
        self.assertIn("w64", qsa_lab.ALL_LAYER_PHASES)
        self.check_service_probes(qsa_hybrid.W64_ARMS, w64=True)

    def test_w64_stream_first(self):
        def response(counts):
            return io.BytesIO(b"\n".join(
                b"data: " + json.dumps(dict(meta_info=dict(prompt_tokens=2, completion_tokens=i))).encode()
                for i in counts) + b"\n\ndata: [DONE]\n")

        with patch.object(qsa_lab.urllib.request, "urlopen",
                          side_effect=[response([0, 1, 2, 3, 4]), response([1, 2])]), \
                patch.object(qsa_lab.time, "perf_counter_ns", side_effect=[0, 3000000, 0, 2]):
            self.assertEqual(qsa_lab.stream_first(SimpleNamespace(port=1234), [1, 2]),
                             dict(ttft_ms=3.0, first_tokens=1))
            with self.assertRaises(ValueError):
                qsa_lab.stream_first(SimpleNamespace(port=1234), [1, 2])

    def check_service_probes(self, variants, **opts):
        state = bytearray(qsa_hybrid.CONTROL_SIZE)

        def generate(a, n, seed=42, output=4, **kwargs):
            if n == 2047:
                self.assertEqual(state[12], qsa_hybrid.RESET_PEAK)
                state[1] = 10
            else:
                self.assertEqual(n, 16384)
                state[4] = 10
            state[9] = output
            return dict(output_ids=[state[11]] * output, text="Violet")

        with tempfile.TemporaryDirectory() as directory, patch.object(qsa_lab, "generate", generate), \
                patch.object(qsa_lab, "lookup_prompt", return_value=([1], "Violet")), \
                redirect_stdout(io.StringIO()):
            path = Path(directory)
            qsa_lab.fixed_service(None, state, path, **opts)
            qsa_lab.quality(None, state, path, False, e2e=True, **opts)
            qsa_lab.service_memory(None, state, path, **opts)
            seen = set()
            for file, arms, count in (("fixed", variants[1:], 2),
                                      ("quality", variants, 6),
                                      ("memory_cases", variants, 3)):
                rows = [json.loads(x) for x in (path / f"{file}.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), len(arms) * count)
                self.assertEqual(len({r["case"] for r in rows}), len(rows))
                for arm in arms:
                    self.assertEqual(sum(r["variant"] == arm for r in rows), count)
                if file != "memory_cases":
                    for row in rows:
                        self.assertNotIn(row["case"], seen)
                        seen.add(row["case"])
                        token = row["tested"] if file == "fixed" else row["tested"][0]
                        self.assertEqual(qsa_hybrid.SERVICE_VARIANTS[token], row["variant"])
            self.assertFalse(any(state))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "need torch")
    def test_service_replaces_output_or_falls_back(self):
        import torch
        import sys
        from unittest.mock import Mock

        n = 4096
        q, k, v = [torch.empty(n, h, 256, device="meta", dtype=torch.bfloat16) for h in (16, 2, 2)]
        indices = torch.empty(n, 2051, device="meta", dtype=torch.int32)
        cu = torch.empty(2, device="meta", dtype=torch.int64)
        original = Mock(return_value="original")
        replacement = Mock(return_value="optimized")
        modules = {"sglang.srt.batch_invariant_ops": SimpleNamespace(is_batch_invariant_mode_enabled=lambda: False),
                   "qsa_service": SimpleNamespace(forward=replacement)}
        state = bytearray(qsa_hybrid.CONTROL_SIZE)

        def invoke():
            return qsa_hybrid.dispatch(original, 3, "EXTEND", [n], n, q, k, v, n, indices, cu, 0.0625)

        with patch.dict(sys.modules, modules), patch.object(torch.cuda, "is_current_stream_capturing", return_value=False), \
                patch.multiple(qsa_hybrid, _control=state, _frozen={}, _logits=[]):
            qsa_lab.switch(state, qsa_hybrid.SERVICE)
            self.assertEqual(invoke(), "original")
            for arm in (1, 2, 3, 4, 5):
                state[11] = arm
                self.assertEqual(invoke(), "optimized")
                self.assertEqual(replacement.call_args.kwargs["variant"], qsa_hybrid.SERVICE_VARIANTS[arm])
            self.assertEqual(original.call_count, 1)
            replacement.return_value = None
            self.assertEqual(invoke(), "original")
            self.assertEqual(state[1], 1)
            self.assertEqual(original.call_count, 2)

    def test_service_quality_keeps_aa_controls(self):
        state = bytearray(qsa_hybrid.CONTROL_SIZE)

        def sample(*args, **kwargs):
            state[9] = 16
            if state[0] == qsa_hybrid.COMPARE and state[11]:
                state[4] = 10
            return dict(text=" Violet.", output_ids=[state[11]] * 16)

        with tempfile.TemporaryDirectory() as directory, patch.object(qsa_lab, "generate", sample), \
                patch.object(qsa_lab, "lookup_prompt", return_value=([1], "Violet")), \
                redirect_stdout(io.StringIO()):
            path = Path(directory)
            qsa_lab.quality(None, state, path, False, e2e=True)
            rows = [json.loads(x) for x in (path / "quality.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 36)
        for i, arm in enumerate(qsa_hybrid.SERVING_ARMS):
            group = [r for r in rows if r["variant"] == arm]
            self.assertEqual(len(group), 12)
            self.assertEqual(sum("target" in r for r in group), 8)
            self.assertTrue(all(r["tested"][0] == i and r["baseline"][0] == 0 for r in group))

    @unittest.skipUnless(importlib.util.find_spec("safetensors") and importlib.util.find_spec("torch"),
                         "optional offline model cache check")
    def test_snapshot_requires_all_indexed_tensors(self):
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            config = root / "config.json"
            config.write_text("{}")
            name = "part.safetensors"
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": name}}))
            with patch.dict(LOCK["model"], config_sha256=sha256(config)):
                with self.assertRaises(FileNotFoundError):
                    check_snapshot(root)
                save_file({"b": torch.ones(1)}, root / name)
                with self.assertRaisesRegex(ValueError, "Missing weights"):
                    check_snapshot(root)
                save_file({"a": torch.ones(1)}, root / name)
                check_snapshot(root)
                config.write_text("[]")
                with self.assertRaisesRegex(ValueError, "Unexpected model"):
                    check_snapshot(root)

    def test_union_ncu_separates_same_shape_launches(self):
        args = ncu_command(Path("traces"), 9, union=True)
        self.assertEqual(args[args.index("--launch-count") + 1], "9")
        names = ["_sparse_gqa_prefill", *(["_mark", "_pack", "_attend"] * 2), "_attend", "_attend"]
        self.assertTrue(all(name in args[args.index("--kernel-name") + 1] for name in names))
        labels = report.union_labels(names)
        self.assertEqual(len(set(labels)), 9)
        self.assertEqual(labels[6], "packed:_attend")
        self.assertEqual(labels[-1], "packed_wide:_attend")
        with self.assertRaises(ValueError):
            report.union_labels(names[:-1])
        with self.assertRaises(ValueError):
            report.union_labels(names[::-1])

    def test_hier_ncu(self):
        names = ["_mark", "_pack", "_attend", "_mark", "_pack3", "_hier_attend",
                 "_attend", "_hier_attend", "_hier_attend"]
        args = ncu_command(Path("traces"), 9, union=True, hier=True)
        self.assertTrue(all(name in args[args.index("--kernel-name") + 1] for name in names))
        self.assertEqual(len(set(report.hier_labels(names))), 9)
        with self.assertRaises(ValueError):
            report.hier_labels(names[:-1])

    def test_hier_phase_and_report(self):
        state = bytearray(qsa_hybrid.CONTROL_SIZE)
        checks = dict(registers=255, spills=4, shared_bytes=51200, fp32=dict(max_abs=0.001),
                      vs_row=dict(rel_l2=0.001))
        full = dict(g4=4., g8=5., reorder=4.1, p16=3.6, s16=4., p32=3.9)
        rows = [dict(case=i, layer=layer, n=n, useful=0.6, work={"16": dict(saved_fraction=0.2)},
                     blocks=[800] * ((n - 2048) // 4), pairs=[160] * ((n - 2048) // 4),
                     checks=dict.fromkeys(full, checks),
                     medians=dict(full=full, attention=dict.fromkeys(full, 3.), build=dict(g4=0.1, hier=0.2)))
                for i, n in enumerate((4096, 4096, 16384, 16384)) for layer in (3, 39)]
        actions = []
        with tempfile.TemporaryDirectory() as directory, patch.object(qsa_lab, "generate",
                side_effect=lambda *a, **kw: actions.append(state[0])), patch.object(
                qsa_lab, "lookup_prompt", return_value=([1], "code")), patch.object(
                qsa_lab, "counts"), redirect_stdout(io.StringIO()) as log:
            path = Path(directory) / "hier.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)))
            qsa_lab.tail_measurements(None, state, path.parent, "hier")
            self.assertEqual(actions, [qsa_hybrid.HIER] * 4)
            self.assertEqual(state[0], qsa_hybrid.BASE)
            self.assertIn("16384 p16 paired time saved vs G4=+10.00%", log.getvalue())
            self.assertIn("16K q[12288:16384] median useful=64.05%->80.06%", log.getvalue())
            for row in rows:
                m = row["medians"]
                m["build"]["fused"] = 0.15
                m["full"] = dict(full, p16_fused=3.5, s16_fused=3.8)
                m["attention"] = dict.fromkeys(m["full"], 3.)
                row["checks"] = dict.fromkeys(m["full"], checks)
            path.write_text("\n".join(map(json.dumps, rows)))
            report.show_hier(path, real=True)
            self.assertIn("16384 s16_fused paired time saved vs G4=+5.00%", log.getvalue())
            rows[-1]["medians"]["full"].pop("s16_fused")
            path.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, "Inconsistent hierarchical variants"):
                report.show_hier(path, real=True)
            path.write_text("\n".join(map(json.dumps, rows[:-1] + [rows[0]])))
            with self.assertRaises(ValueError):
                report.show_hier(path, real=True)

    def test_adaptive_profile(self):
        stages = ["_mark", "_pack", "_attend", "_mark", "_pack3", "_hier_attend"]
        labels = report.adaptive_labels(stages * 2)
        self.assertEqual(len(set(labels)), 12)
        self.assertEqual(labels[8], "g8_4k.early:_attend")
        self.assertEqual(labels[11], "g8_4k.late:_hier_attend")
        with self.assertRaises(ValueError):
            report.adaptive_labels(stages * 2 + ["_mark"])

    def test_hmma_gap_samples(self):
        from hier_ncu import gap_samples
        matches = [(3, 1), (1, 1), (2, 3), (12, 4)]
        samples = gap_samples(matches, [1, 2, 3, 4], [0, 6, 2, 3, 5])
        self.assertEqual(samples, {"0-1": 6, "2-3": 3, "4+": 5, "other": 2})

    def test_operator_counter_order(self):
        cmd = ncu_command(Path("traces"), 26, union=True, hier=True, operator=True)
        kernels = cmd[cmd.index("--kernel-name") + 1]
        heads = ["_finite"] * 3 + ["_guard_mark", "_ordered_prefix"]
        names = ["_sparse_gqa_prefill", "_attend", "_attend", "_hier_attend", "_sparse_gqa_prefill"]
        names += (heads + ["_pack", "_attend"]) * 2 + heads + ["_pack3", "_hier_attend"]
        for name in names:
            self.assertIn(name, kernels)
        labels = report.operator_labels(names)
        self.assertEqual(len(set(labels)), 26)
        self.assertEqual(labels[3], "tail/v2:_hier_attend")
        self.assertEqual(labels[4], "operator/base:_sparse_gqa_prefill")
        self.assertEqual(labels[-1], "operator/v2/6:_hier_attend")
        with self.assertRaisesRegex(ValueError, "launch sequence"):
            report.operator_labels(names[:-1])

    def test_fusion_report(self):
        rows = []
        for case in (2, 3):
            for layer in range(3, 40, 4):
                for reverse in (False, True):
                    arms = ["v2", "w64", "w64_fused"]
                    times = {name: {a: 1.0 if a == "w64_fused" else 2.0
                                    for a in (arms[::-1] if reverse else arms)
                                    if name != "search_pack" or a != "v2"}
                             for name in ("search_pack", "build", "full", "operator")}
                    ms = {s: {a: [v] * 6 for a, v in t.items()} for s, t in times.items()}
                    checks = dict(w64=dict(work=42),
                                  w64_fused=dict(work=42, output_bitwise=True, table_bitwise=True))
                    rows.append(dict(case=f"case{case}-layer{layer}", reverse=reverse, ms=ms, medians=times,
                                     run="capture", gpu="H100", repeats=6, checks=checks))
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as log:
            path = Path(folder) / "fusion.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)))
            report.show_fusion(path)
            self.assertEqual(log.getvalue().count("vs w64: +10.00000 ms +50.000%"), 8)
            rows[0]["checks"]["w64_fused"]["output_bitwise"] = False
            path.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, "checks"):
                report.show_fusion(path)
            path.write_text("\n".join(map(json.dumps, rows[1:])))
            with self.assertRaisesRegex(ValueError, "complete paired"):
                report.show_fusion(path)

    def test_w64_counter_order(self):
        cmd = ncu_command(Path("traces"), 190, union=True, hier=True, operator=True, w64=True)
        names = ["_sparse_gqa_prefill", "_hier_attend", "_hier_attend", "_sparse_gqa_prefill"]
        guard = ["_finite"] * 3 + ["_guard_mark", "_ordered_prefix"]
        names += guard + ["_pack3", "_hier_attend"]
        names += guard + ["_regroup", "_pack_ordered", "_hier_attend"]
        self.assertEqual(cmd[cmd.index("--launch-count") + 1], "190")
        for name in names:
            self.assertIn(name, cmd[cmd.index("--kernel-name") + 1])
        labels = report.operator_labels(names * 10, w64=True)
        self.assertEqual(labels[2], "tail/w64:_hier_attend")
        self.assertEqual(labels[-3], "operator/w64/5:_regroup")
        with self.assertRaises(ValueError):
            report.operator_labels(names * 9, w64=True)
        with self.assertRaises(ValueError):
            report.operator_labels(names * 9 + names[::-1], w64=True)

    def test_w64_counter_join(self):
        import w64_report

        guard = ["_finite"] * 3 + ["_guard_mark", "_ordered_prefix"]
        names = (["_sparse_gqa_prefill", "_hier_attend", "_hier_attend", "_sparse_gqa_prefill"]
                 + guard + ["_pack3", "_hier_attend"]
                 + guard + ["_regroup", "_pack_ordered", "_hier_attend"]) * 10
        raw = [((label, "grid", "block"), {}) for label in report.operator_labels(names, w64=True)]
        ops = [{"HMMA": 4 * (i // 19 + 1)} for i in range(len(names))]
        data = {(2, l): dict(checks={a: dict(work=dict(cells=i + 1)) for a in ("v2", "w64")})
                for i, l in enumerate(w64_report.LAYERS)}
        with patch.object(w64_report, "read_qsa_ncu", return_value=raw), \
                patch.object(w64_report, "sass_counts", return_value=ops):
            rows = list(w64_report.counter_rows(Path("."), 2, data))
            self.assertEqual((rows[18]["layer"], rows[19]["layer"], rows[-1]["layer"]), (3, 7, 39))
            self.assertEqual(rows[-3]["kernel"], "_regroup")
            ops[-1]["HMMA"] += 1
            with self.assertRaisesRegex(ValueError, "HMMA mismatch"):
                list(w64_report.counter_rows(Path("."), 2, data))

    def test_operator_four_way(self):
        state = bytearray(qsa_hybrid.CONTROL_SIZE)
        calls = []
        times = dict(attention=dict(base=6., packed=4., g4_aligned=3.8, v2=3.),
                     operator=dict(base=8., packed=5., g4_aligned=4.8, v2=4.))
        rows = [dict(case=case, layer=layer, n=16384, medians=times,
                     checks={a: dict(prefix_bitwise=True, tail_bitwise=True) for a in qsa_hybrid.V2_ARMS},
                     ms={k: {a: [t]*36 for a, t in d.items()} for k, d in times.items()})
                for case in (2, 3) for layer in range(3, 40, 4)]
        with tempfile.TemporaryDirectory() as folder, patch.object(qsa_lab, "generate",
                side_effect=lambda a, n, *args, **kw: calls.append((state[0], state[8], n))), patch.object(
                qsa_lab, "lookup_prompt", return_value=([1], "code")), patch.object(
                qsa_lab, "counts"), redirect_stdout(io.StringIO()) as log:
            path = Path(folder) / "operator.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)))
            qsa_lab.tail_measurements(None, state, path.parent, "operator")
            self.assertEqual(calls, [(qsa_hybrid.OPERATOR, i, 16384) for i in (2, 3)])
            self.assertEqual(log.getvalue().count("v2 vs base 2.0000x saved=+50.00%"), 2)
            path.write_text(json.dumps(rows[0]))
            with self.assertRaisesRegex(ValueError, "layer matrix"):
                report.show_operator(path, real=True)
            rows[0]["checks"]["v2"]["tail_bitwise"] = False
            path.write_text(json.dumps(rows[0]))
            with self.assertRaisesRegex(ValueError, "output checks"):
                report.show_operator(path)
            rows[1]["ms"]["operator"]["base"].pop()
            path.write_text(json.dumps(rows[1]))
            with self.assertRaisesRegex(ValueError, "samples"):
                report.show_operator(path)

    def test_v2_phase_and_report(self):
        stages = ["_attend"] * 2 + ["_hier_attend"] * 4
        self.assertEqual(report.v2_labels(stages), [
            "g4_aligned:_attend", "g4_same:_attend", "v1_zero:_hier_attend",
            "v2_zero:_hier_attend", "v1:_hier_attend", "v2:_hier_attend"])
        with self.assertRaisesRegex(ValueError, "six ordered"):
            report.v2_labels(stages[:-1])
        state = bytearray(qsa_hybrid.CONTROL_SIZE)
        calls = []
        attention = dict(g4_aligned=4., g4_same=4., v1_zero=4.5, v2_zero=4.1, v1=3.8, v2=3.6)
        times = dict(attention=attention, full=dict(g4_aligned=4., v1=3.9, v2=3.8))
        rows = [dict(case=i, layer=layer, n=16384, work=dict(saved_fraction=0.2),
                     checks={k: dict(bitwise=k in ("v1_zero", "v2_zero", "v2")) for k in attention},
                     medians=times, ms={k: {arm: [t]*36 for arm, t in d.items()} for k, d in times.items()})
                for i in (2, 3) for layer in range(3, 40, 4)]
        with tempfile.TemporaryDirectory() as folder, patch.object(qsa_lab, "generate",
                side_effect=lambda a, n, *args, **kw: calls.append((state[0], state[8], n))), patch.object(
                qsa_lab, "lookup_prompt", return_value=([1], "code")), patch.object(
                qsa_lab, "counts"), redirect_stdout(io.StringIO()) as log:
            path = Path(folder) / "v2.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)))
            qsa_lab.tail_measurements(None, state, path.parent, "v2")
            self.assertEqual(calls, [(qsa_hybrid.V2, i, 16384) for i in (2, 3)])
            self.assertEqual(state[0], qsa_hybrid.BASE)
            self.assertIn("attention v2_zero vs g4_same -2.50%", log.getvalue())
            self.assertIn("full v2 vs g4_aligned +5.00%", log.getvalue())
            path.write_text(json.dumps(rows[0]))
            with self.assertRaisesRegex(ValueError, "layer matrix"):
                report.show_reload(path, real=True)
            rows[0]["checks"]["v2_zero"]["bitwise"] = False
            path.write_text(json.dumps(rows[0]))
            with self.assertRaisesRegex(ValueError, "bitwise"):
                report.show_reload(path)
            rows[1]["ms"]["attention"]["v2"].pop()
            path.write_text(json.dumps(rows[1]))
            with self.assertRaisesRegex(ValueError, "Invalid reload samples"):
                report.show_reload(path)

    def test_reload_phase_and_report(self):
        stages = ["_attend"] * 2 + ["_hier_attend"] * 4
        self.assertEqual(report.reload_labels(stages)[-1], "reload:_hier_attend")
        aligned = stages + ["_attend"] + ["_hier_attend"] * 3
        self.assertEqual(report.reload_labels(aligned)[-1], "aligned:_hier_attend")
        with self.assertRaisesRegex(ValueError, "six or ten"):
            report.reload_labels(stages[:-1])
        state = bytearray(qsa_hybrid.CONTROL_SIZE)
        attention = dict.fromkeys(report.RELOAD_ORDER, 4.0)
        full = {"g4": 4.0, "s16": 4.0, "reload": 3.8}
        times = {"full": full, "attention": attention}
        rows = [dict(n=16384, case=i, layer=layer, work=dict(saved_fraction=0.2),
                     checks={name: dict(bitwise=True) for name in attention}, medians=times,
                     ms={k: {name: [t]*36 for name, t in d.items()} for k, d in times.items()})
                for i in (2, 3) for layer in range(3, 40, 4)]
        calls = []
        with tempfile.TemporaryDirectory() as folder, patch.object(qsa_lab, "generate",
                side_effect=lambda a, n, *args, **kw: calls.append((state[0], state[8], n))), patch.object(
                qsa_lab, "lookup_prompt", return_value=([1], "code")), patch.object(
                qsa_lab, "counts"), redirect_stdout(io.StringIO()) as log:
            path = Path(folder) / "reload.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)))
            qsa_lab.tail_measurements(None, state, path.parent, "reload")
            self.assertEqual(calls, [(qsa_hybrid.RELOAD, i, 16384) for i in (2, 3)])
            self.assertEqual(state[0], qsa_hybrid.BASE)
            self.assertIn("full reload vs s16 +5.00%", log.getvalue())
            rows[0]["checks"]["reload"]["bitwise"] = False
            path.write_text(json.dumps(rows[0]))
            with self.assertRaisesRegex(ValueError, "bitwise"):
                report.show_reload(path)

            row = rows[1]
            for name in report.ALIGNED_ORDER:
                row["checks"][name] = dict(bitwise=True)
                row["medians"]["attention"][name] = 4.0
                row["ms"]["attention"][name] = [4.0] * 40
                if name in ("g4_aligned", "aligned_only", "aligned"):
                    t = 3.6 if name == "aligned" else 4.0
                    row["medians"]["full"][name] = t
                    row["ms"]["full"][name] = [t] * 36
            path.write_text(json.dumps(row))
            report.show_reload(path)
            self.assertIn("full aligned vs g4_aligned +10.00%", log.getvalue())
            row["checks"]["aligned_zero"]["bitwise"] = False
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "bitwise"):
                report.show_reload(path)

    def test_adaptive_phase_and_report(self):
        self.check_position_report(lazy=False)

    def test_archived_lazy_report(self):
        self.check_position_report(lazy=True)

    def check_position_report(self, lazy):
        from qsa_adaptive import LAYERS, REPEATS, SCHEDULES, UNIFORM

        state = bytearray(qsa_hybrid.CONTROL_SIZE)
        times = dict.fromkeys(SCHEDULES, 4.)
        times["g8_4k"] = 3.8
        phase = "lazy" if lazy else "adaptive"
        repeats = report.LAZY_REPEATS if lazy else REPEATS
        if lazy:
            times.update(s16_lazy=3.9, g8_4k_lazy=3.42)
        stages = ("full", "build", "attention")
        rows = [dict(n=16384, layer=layer, case=case,
                     samples=[i for b in (4096, 8192) for i in range(b-8, b+8)],
                     checks={k: dict(split_bitwise=k not in UNIFORM) for k in times},
                     work=dict.fromkeys(times, dict(kv_slots=32, score_cells=128)),
                     medians=dict.fromkeys(stages, times),
                     ms={s: {k: [v] * repeats for k, v in times.items()} for s in stages})
                for case in (2, 3) for layer in LAYERS]
        if lazy:
            for row in rows:
                for name in report.LAZY_CONTROLS:
                    row["checks"][name].update(s16_kernel=dict(shared_bytes=51200),
                                               rescale=dict(skipped=2, private_rounds=3, all_rounds=7))
        calls = []
        with tempfile.TemporaryDirectory() as directory, patch.object(qsa_lab, "generate",
                side_effect=lambda a, n, *args, **kw: calls.append((state[0], state[8], n))), patch.object(
                qsa_lab, "lookup_prompt", return_value=([1], "code")), patch.object(
                qsa_lab, "counts"), redirect_stdout(io.StringIO()) as log:
            path = Path(directory) / f"{phase}.jsonl"

            def write(data):
                path.write_text("\n".join(map(json.dumps, data)))

            write(rows)
            if lazy:
                self.assertNotIn(phase, qsa_lab.TAIL_ACTIONS)
                report.show_adaptive(path, real=True, lazy=True)
            else:
                qsa_lab.tail_measurements(None, state, path.parent, phase)
                self.assertEqual(calls, [(qsa_hybrid.ADAPTIVE, i, 16384) for i in (2, 3)])
                self.assertEqual(state[0], qsa_hybrid.BASE)
            self.assertIn("vs s16_fused=+5.00%", log.getvalue())
            self.assertIn("wins=20/20", log.getvalue())
            if lazy:
                self.assertIn("g8_4k_lazy vs g8_4k=+10.00%", log.getvalue())
                self.assertIn("skipped=40/60", log.getvalue())
                counts = rows[0]["checks"]["s16_lazy"]["rescale"]
                counts.update(skipped=0, private_rounds=0)
                write(rows[:1])
                report.show_adaptive(path, lazy=True)
                self.assertIn("n/a of private rounds", log.getvalue())
                counts["skipped"] = 1
                write(rows)
                with self.assertRaisesRegex(ValueError, "Invalid lazy rescale counts"):
                    report.show_adaptive(path, real=True, lazy=True)
                counts["skipped"] = 0
            write(rows[:-1] + [rows[0]])
            with self.assertRaisesRegex(ValueError, "layer matrix"):
                report.show_adaptive(path, real=True, lazy=lazy)
            write([dict(rows[0], n=4096)])
            with self.assertRaisesRegex(ValueError, "16K"):
                report.show_adaptive(path, lazy=lazy)
            rows[0]["ms"]["full"]["g8_4k"].pop()
            write(rows)
            with self.assertRaisesRegex(ValueError, "Invalid adaptive samples"):
                report.show_adaptive(path, real=True, lazy=lazy)

    def test_hierarchical_sass_distances(self):
        from hier_ncu import first_uses, hot_loops, source_csv

        sample = io.StringIO(
            '"Kernel Name","_hier_attend",\n'
            '"Address","Source","Instructions Executed","stall_short_sb (Not Issued)"\n'
            '"0x10","LDSM.16.M88.4 R16, [R20]","1,024",0\n'
            '"0x20","LDSM.16.M88.4 R24, [R21]","1,024",0\n'
            '"0x30","HMMA.16816.F32.BF16 R0, R16, R24, RZ","1,024",7\n'
            '"0x40","@P0 BRA 0x10","1,024",0\n'
            '"0x50","BRA 0x50",0,0\n')
        [(name, code)] = source_csv(sample)
        self.assertEqual(name, "_hier_attend")
        [loop] = hot_loops(code)
        self.assertEqual(loop[0].count, 1024)
        self.assertEqual(loop[2].samples["stall_short_sb (Not Issued)"], 7)
        self.assertEqual(first_uses(loop), [(1, 2), (0, 2)])
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            first_uses([loop[0], *loop])
        loop[2].count = 1000
        with self.assertRaisesRegex(ValueError, "constant-work"):
            hot_loops(code)

    def test_lazy_sass(self):
        def kernel(fmul):
            return ('"Kernel Name","_hier_attend",\n"Address","Source","Instructions Executed"\n'
                    '"0x10"," HMMA.16816.F32.BF16 R0, R1","1,024"\n'
                    f'"0x20"," @P0 FMUL R0, R1, R0","{fmul}"\n')

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()) as log:
            path = Path(directory) / "lazy-sass.csv"
            path.write_text("".join(map(kernel, (100, 75, 90, 81))))
            report.show_lazy_sass(path)
            self.assertIn("s16_lazy vs s16_fused FMUL saved=+25.00%", log.getvalue())
            self.assertIn("g8_4k_lazy vs g8_4k FMUL saved=+10.00%", log.getvalue())
            path.write_text(kernel(100))
            with self.assertRaisesRegex(ValueError, "Incomplete lazy"):
                report.show_lazy_sass(path)

    def test_union_reporting_includes_preparation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "union.jsonl"
            row = dict(case=1, n=4096, layer=3, rows=4, logical_reuse=2., useful=0.5,
                       medians=dict(row=3., build=0.7, attention=1., full=2.), fp32=dict(max_abs=0.001))
            path.write_text(json.dumps(row))
            with redirect_stdout(io.StringIO()) as log:
                report.show_union(path)
            self.assertIn("speedup=1.500x", log.getvalue())
            row.update(workspace_bytes=1024, packed_workspace_bytes=512, checks={})
            t = row["medians"]
            t.update(packed_build=0.4, packed_full=1., wide_full=1.8, packed_wide_full=1.5)
            for prefix in ("", "wide_", "packed_", "packed_wide_"):
                row["checks"][prefix + "full"] = dict(fp32=row["fp32"], registers=100,
                                                      warps=4 if "wide" in prefix else 2, spills=0)
                t[prefix + "attention"] = 0.5
            path.write_text(json.dumps(row))
            with redirect_stdout(io.StringIO()) as log:
                report.show_union(path)
            self.assertIn("layout gain normal=2.000x wide=1.200x", log.getvalue())
            self.assertIn("full=1.5000 ms speedup=2.000x", log.getvalue())

    def test_union_phase_requires_both_layers_and_three_widths(self):
        state = bytearray(qsa_hybrid.CONTROL_SIZE)
        rows = [dict(case=i, layer=layer, rows=g)
                for i in range(4) for layer in (3, 39) for g in (2, 4, 8)]
        with tempfile.TemporaryDirectory() as directory, patch.object(qsa_lab, "generate"), \
                patch.object(qsa_lab, "lookup_prompt", return_value=([1], "code")), \
                patch.object(qsa_lab, "counts"), redirect_stdout(io.StringIO()):
            path = Path(directory) / "union.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)))
            qsa_lab.tail_measurements(None, state, path.parent, "union")
            self.assertEqual(state[0], qsa_hybrid.BASE)
            path.write_text("\n".join(map(json.dumps, rows[:-1])))
            with self.assertRaises(ValueError):
                qsa_lab.tail_measurements(None, state, path.parent, "union")

    def test_union_summary_pairs_before_aggregation(self):
        rows = []
        for case, n in enumerate((4096, 4096, 16384, 16384)):
            for layer in (3, 39):
                for g in (2, 4, 8):
                    # Median ratio is 1.5, ratio of medians is 101/100.
                    base, experiment = (2., 1.) if layer == 3 else (100., 100.)
                    rows.append(dict(case=case, layer=layer, n=n, rows=g, useful=0.5,
                                     blocks=[9, 8] if g == 4 else [16],
                                     medians=dict(row=base, full=base, packed_full=experiment,
                                                  packed_wide_full=experiment),
                                     checks=dict(full=dict(vs_row=dict(rel_l2=0.001)))))
        with redirect_stdout(io.StringIO()) as log:
            report.summarize_union(rows)
        self.assertIn("speedup=1.500x", log.getvalue())
        self.assertIn("J4 3 J8 2", log.getvalue())
        with self.assertRaises(ValueError):
            report.summarize_union(rows[:-1] + [rows[0]])

    def test_shapes(self):
        for name, lengths in CASES.items():
            self.assertEqual(sum(lengths), 192 if name == "smoke" else 16384)

    def test_control(self):
        auto = parse([])
        forced = parse(["--backend", "flashinfer"])
        s0, c0 = commands(auto, 4096, "file")
        s1, c1 = commands(forced, 4096, "file")
        self.assertEqual(s1, s0 + ["--linear-attn-prefill-backend", "flashinfer"])
        self.assertEqual(c0, c1)
        self.assertNotIn("--profile", c0)
        self.assertIn("--profile", commands(parse(["--profile", "--lengths", "4096"]), 4096, "file")[1])
        log = "GDN kernel dispatcher: decode=TritonGDNKernel, extend=FlashInferGDNKernel, verify=..."
        self.assertEqual(resolved_backend(log, "auto"), "FlashInferGDNKernel")
        with self.assertRaises(RuntimeError):
            resolved_backend(log, "triton")
        with self.assertRaises(RuntimeError):
            resolved_backend("", "auto")

    def test_nsys_profile(self):
        args = parse(["--nsys", "--lengths", "16384"])
        self.assertTrue(args.profile)
        server, client = commands(args, 16384, "unused", Path("/lab/run/traces"))
        self.assertEqual(server[:2], ["nsys", "profile"])
        self.assertIn("--capture-range=cudaProfilerApi", server)
        self.assertIn("--cuda-graph-trace=node", server)
        self.assertIn("/lab/run/traces/server", server)
        self.assertEqual(client[-3:], ["--profile", "--profile-activities", "CUDA_PROFILER"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse(["--nsys", "--lengths", "4096", "--rounds", "2"])

    def test_qsa_profile_scope(self):
        args = parse(["--ncu-qsa", "--lengths", "16384", "--requests", "1"])
        self.assertTrue(args.profile)
        server, client = commands(args, 16384, "unused")
        self.assertNotIn("nsys", server)
        self.assertEqual(client[-3:], ["--profile", "--profile-activities", "CUDA_PROFILER"])
        self.assertIn("--watchdog-timeout", server)
        ncu = ncu_command(Path("/lab/traces"), args.ncu_launches)
        for flag, value in (("--profile-from-start", "off"), ("--target-processes", "all"),
                            ("--kernel-name", "_sparse_gqa_prefill"), ("--launch-count", "2")):
            self.assertEqual(ncu[ncu.index(flag) + 1], value)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse(["--ncu-qsa", "--nsys", "--lengths", "16384"])

    def test_hybrid_path_accounting(self):
        state = bytearray(qsa_hybrid.CONTROL_SIZE)
        qsa_lab.switch(state, qsa_hybrid.HYBRID, True)
        state[4], state[6] = 10, 10
        self.assertEqual(qsa_lab.counts(state, 4), [10, 0, 10, 0])
        with self.assertRaises(RuntimeError):
            qsa_lab.counts(state, 5)
        state[1] = 1
        with self.assertRaises(RuntimeError):
            qsa_lab.counts(state, 4)
        qsa_lab.switch(state, qsa_hybrid.BASE)
        self.assertFalse(any(state))

    def test_static_memory_budget(self):
        flag = "--mem-fraction-static"
        server, client = commands(parse([]), 4096, "file")
        self.assertNotIn(flag, server)
        self.assertEqual(commands(parse([flag, "0.82"]), 4096, "file"),
                         (server + [flag, "0.82"], client))
        for bad in ("0", "1", "nan"):
            with self.subTest(value=bad), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse([flag, bad])

    def test_reject_failed_requests_and_redact(self):
        args = parse([])
        row = dict.fromkeys(METRICS, 1.0)
        row.update(completed=5, total_input_tokens=5 * 4096, total_output_tokens=5 * 64,
                   server_info={"not_for_export": True})
        self.assertNotIn("server_info", validate(row, args, 4096))
        for bad in ({"completed": 4}, {"total_input_tokens": 1}, {"p99_itl_ms": float("nan")}):
            with self.assertRaises(ValueError):
                validate(row | bad, args, 4096)

    def test_report_separates_profile_and_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("good", "profile", "partial"):
                folder = Path(tmp) / name
                folder.mkdir()
                info = {"runtime": {"gpu": "mock"}, "args": dict(vars(parse([])), profile=name == "profile")}
                (folder / "manifest.json").write_text(json.dumps(info))
                if name != "partial":
                    (folder / "COMPLETE").touch()
                row = dict.fromkeys(METRICS, 1.5)
                row.update(backend="auto", resolved="TritonGDNKernel", length=4096)
                (folder / "serving.jsonl").write_text(json.dumps(row))
            output = io.StringIO()
            with redirect_stdout(output):
                report.show_runs(Path(tmp))
            self.assertEqual(output.getvalue().count("median_ttft_ms=1.50"), 1)

    def test_kineto_units(self):
        ev = {"cat": "kernel", "ph": "X", "name": "k", "dur": 500}
        self.assertEqual(report.kernels([ev, ev, ev | {"cat": "cpu_op"}]), [(1.0, 2, "k")])

    def test_nsight_pool_breakdown(self):
        layer = [
            "fused_qkv_split_gdn_prefill_kernel", "fused_gdn_gating", "l2norm_fwd",
            "l2norm_fwd", "exp_kernel_cuda", "launch_clamp_scalar", "direct_copy_kernel",
            "compare_scalar", "vectorized_gather_kernel", "FillFunctor", "where_kernel",
            "direct_copy_kernel", "FullyFusedDeltaRule", "FillFunctor", "where_kernel",
            "index_copy_kernel",
        ]
        names = ["compute_position_kernel"] + layer * 30 + ["_sparse_gqa_prefill"] * 10
        batch = [dict(name=name, start=i * 2000, end=i * 2000 + 1000, gridX=4096)
                 for i, name in enumerate(names)]
        batch[0]["gridX"] = 3
        data = report.prefill_stats(batch)
        self.assertEqual((data["mode"], data["seqs"], data["tokens"]), ("native", 3, 4096))
        self.assertEqual((data["pool_ms"], data["core_ms"], data["gdn_ms"]), (0.27, 0.03, 0.48))
        batch[9]["name"] = "unrelated_copy"
        with self.assertRaises(ValueError):
            report.prefill_stats(batch)

    @unittest.skipUnless(HELPERS.exists() and (UP / "flashinfer").exists()
                         and (UP / "flashqla").exists(), "fetch pinned upstream sources first")
    def test_reference_files(self):
        self.assertEqual(sha256(HELPERS.parents[2] / "qsa/sparse_attn.py"), SOURCE_SHA)
        roots = {"sglang": UP / "sglang/python", "flashinfer": UP / "flashinfer",
                 "flash_qla": UP / "flashqla"}
        for rel, expected in LOCK["runtime_files"].items():
            self.assertEqual(sha256(roots[rel.split("/")[0]] / rel), expected)
        cli = (UP / "sglang/python/sglang/benchmark/serving.py").read_text()
        for option in commands(parse(["--lengths", "64", "--profile"]), 64, "file")[1]:
            if option.startswith("--"):
                self.assertIn(f'"{option}"', cli)
        for lib, rel in [("flashinfer", "flashinfer/gdn_prefill.py"),
                         ("flash_qla", "flash_qla/ops/gated_delta_rule/chunk/__init__.py")]:
            tree = ast.parse((roots[lib] / rel).read_text())
            fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                      and node.name == "chunk_gated_delta_rule")
            names = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
            for call in ast.walk(ast.parse((ROOT / "gdn_probe.py").read_text())):
                key = "fi" if lib == "flashinfer" else "qla"
                if isinstance(call, ast.Call) and getattr(call.func, "id", None) == key:
                    self.assertFalse({arg.arg for arg in call.keywords} - names)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "need torch")
    def test_causal_prefix(self):
        import torch
        idx = torch.tensor([[0, -1, -1, -1], [1, 0, -1, -1], [2, 0, 1, -1]])
        self.assertEqual(qsa_hybrid.check_rows(idx, 3), [])
        for value in (-2, -1, 1, 2, 3, 4):
            idx[1, 1] = value
            self.assertEqual(qsa_hybrid.check_rows(idx, 3), [1])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "need torch")
    def test_reuse_order_and_tiles(self):
        import torch
        x = torch.tensor([[0, -1, -1], [1, 0, -1], [0, 1, 2]])
        self.assertEqual(qsa_hybrid.ordered_prefix(x).tolist(), [True, False, True])
        blocks = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 3, 2], [2, 3, 5, 4]])
        self.assertEqual(qsa_hybrid.pair_stats(blocks, 1),
                         dict(pairs=2, shared=6, same_set=1, aligned=4, same_tile=1, same_order=1))
        self.assertEqual(qsa_hybrid.pair_stats(blocks, 2),
                         dict(pairs=2, shared=6, same_set=1, aligned=2, same_tile=0, same_order=0))

    @unittest.skipUnless(HELPERS.exists(), "fetch pinned SGLang sources first")
    def test_paired_source_contract(self):
        for rel, expected in qsa_lab.ORDER_SOURCES.items():
            self.assertEqual(sha256(UP / "sglang/python/sglang" / rel), expected)
        ncu = ncu_command(Path("/lab/traces"), 9, ordered=True)
        self.assertIn("_ordered_prefix", ncu[ncu.index("--kernel-name") + 1])
        self.assertIn("lts__t_sectors.sum", ncu[ncu.index("--metrics") + 1])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "need torch")
    def test_frozen_replay(self):
        import torch
        state = bytearray(qsa_hybrid.CONTROL_SIZE)
        saved = torch.tensor([[0, -1], [0, 1], [0, 1]], dtype=torch.int32)
        fresh = saved.clone()
        fresh[-1] = torch.tensor([1, 0])

        def run(idx):
            return qsa_hybrid.replay_layer(lambda *args: args[4], state, 0, None, None, None,
                                           3, idx, [0, 3], 0.0625)

        with patch.multiple(qsa_hybrid, PAIRED=True, PREFIX=2, _frozen={}, _logits=[]), \
                patch.object(qsa_hybrid, "record") as record:
            state[0], state[4] = qsa_hybrid.CAPTURE, 1
            run(saved)
            state[0], state[3] = qsa_hybrid.REPLAY, 1
            with self.assertRaises(RuntimeError):
                run(fresh)
            qsa_hybrid._frozen.update({i: saved for i in range(1, 10)})
            qsa_hybrid._logits.append(None)
            self.assertTrue(torch.equal(run(fresh), fresh))
            state[10] = 1
            self.assertTrue(torch.equal(run(fresh), saved))
            self.assertFalse(record.call_args.kwargs["order_equal"])
            self.assertTrue(record.call_args.kwargs["set_equal"])
            fresh[-1, 0] = 2
            run(fresh)
            self.assertFalse(record.call_args.kwargs["set_equal"])

    def test_replay_rejects_partial_results(self):
        samples = [dict(case=0, frozen=True, paired=True)]
        with self.assertRaises(ValueError):
            report.show_replay(samples, [dict(case=0, step=0)], [])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "need torch")
    def test_hybrid_shape_guard(self):
        import torch
        def accepts(lengths, mode="EXTEND", pad=0, dtype=torch.bfloat16):
            count = sum(lengths)
            q, k, v = [torch.empty(count, h, 256, device="meta", dtype=dtype) for h in (16, 2, 2)]
            idx = torch.empty(count, 2051, device="meta", dtype=torch.int32)
            cu = torch.empty(len(lengths) + 1, device="meta", dtype=torch.int64)
            return qsa_hybrid.eligible(mode, lengths, count + pad, q, k, v, max(lengths), idx, cu, 0.0625)

        self.assertTrue(accepts([2048]))
        self.assertTrue(accepts([4096] * 3))
        self.assertFalse(accepts([2047]))
        self.assertFalse(accepts([2048, 4096]))
        self.assertFalse(accepts([4096], pad=1))
        self.assertFalse(accepts([4096], mode="DECODE"))
        self.assertFalse(accepts([4096], dtype=torch.float16))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "need torch")
    def test_tail_validity(self):
        import torch
        torch.set_num_threads(1)
        rows = make_indices(torch, 1, 2056, "cpu")
        qsa_hybrid.check_tail(rows, len(rows))
        for row, col, value in [(2048, 2, -1), (2048, 2048, 0), (2051, 2048, 2052),
                                (2051, 0, 2052), (2048, 0, -4)]:
            original = rows[row, col].item()
            rows[row, col] = value
            with self.assertRaises(ValueError):
                qsa_hybrid.check_tail(rows, len(rows))
            rows[row, col] = original
        rows[2048, :4] = rows[2048, 4:8]
        with self.assertRaises(ValueError):
            qsa_hybrid.check_tail(rows, len(rows))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "need torch")
    def test_sort_complete_blocks_only(self):
        import torch
        torch.set_num_threads(1)
        rows = make_indices(torch, 1, 2056, "cpu")[2048:]
        saved = rows.clone()
        result = torch.empty_like(rows)
        qsa_hybrid.canonicalize(rows, result, torch.arange(4, dtype=rows.dtype))
        self.assertTrue(torch.equal(rows, saved))
        self.assertTrue(torch.equal(result[:, :2048], saved[:, :2048].sort(1).values))
        self.assertTrue(torch.equal(result[:, 2048:], saved[:, 2048:]))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "need torch")
    def test_selection_boundary_ties(self):
        import torch
        scores = torch.tensor([[3., 1., 2.], [3., 2., 2.], [6., 5., 1.], [4., 4., 1.]])
        lengths = torch.tensor([1, 3, 3, 3])
        ref = torch.tensor([[0, -1], [0, 1], [0, 1], [0, 1]])
        test = torch.tensor([[0, -1], [0, 2], [1, 0], [0, 1]])
        result = qsa_hybrid.selection_stats(scores, lengths, ref, test)
        self.assertEqual(result, dict(rows=3, changed_set=1, order_only=1, tied=1,
                                      changed_untied=0, wrong_score=0))
        test[2] = torch.tensor([0, 2])
        result = qsa_hybrid.selection_stats(scores, lengths, ref, test)
        self.assertEqual((result["wrong_score"], result["changed_untied"]), (1, 1))
        test[2] = torch.tensor([0, 0])
        with self.assertRaises(ValueError):
            qsa_hybrid.selection_stats(scores, lengths, ref, test)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "need torch")
    def test_qsa_block_indices(self):
        import torch
        torch.set_num_threads(1)
        idx = make_indices(torch, 2, 2056, "cpu")
        self.assertEqual(idx.shape, (4112, 2051))
        self.assertEqual(idx.dtype, torch.int32)
        for pos in (0, 2, 3, 2046, 2047, 2050, 2051, 2055, 2056, 2059):
            n = pos % 2056 + 1
            count = min(n // 4, 512) * 4 + n % 4
            used = idx[pos, :count]
            self.assertEqual(used.unique().numel(), count)
            self.assertTrue(((used >= 0) & (used < n)).all())
            self.assertTrue((idx[pos, count:] == -1).all())
            if n % 4:
                self.assertEqual(used[-1].item(), n - 1)

    @unittest.skipUnless(HELPERS.exists() and importlib.util.find_spec("torch")
                         and importlib.util.find_spec("msgspec"), "need torch, msgspec and sources")
    def test_slot_routing_cpu_stub(self):
        import torch
        torch.set_num_threads(1)
        ops = SimpleNamespace(**runpy.run_path(str(HELPERS)))

        def stub(*, initial_state, output_state, v, state_indices=None, **kwargs):
            if state_indices is None:
                output_state.copy_(initial_state + 1)
            else:
                output_state[state_indices] = initial_state[state_indices] + 1
            return v, output_state

        for mode in ("zero", "nonzero"):
            opts = SimpleNamespace(seed=42, initial=mode, cp="off")
            invoke, original, pool = build_probe(torch, ops, stub, None, [1, 3], opts, "cpu")
            pool.copy_(original)
            ref = invoke("packed")
            expected = pool[2::2].clone()
            torch.testing.assert_close(expected, original[2::2] + 1)
            pool.copy_(original)
            out = invoke("indexed")
            check(torch, original, pool, out, ref, expected, "indexed")
            pool[0].fill_(1)
            with self.assertRaises(RuntimeError):
                check(torch, original, pool, out, ref, expected, "indexed")


if __name__ == "__main__":
    unittest.main()
