"""Report completed runs, Kineto JSON, Qwen4 Systems traces or QSA Compute CSV."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import re
import sqlite3
from statistics import median

from serving import METRICS


def union_labels(names):
    # The two layouts have identical kernel names and launch dimensions.
    stages = ("_mark", "_pack", "_attend")
    expected = ["_sparse_gqa_prefill", *stages, *stages, "_attend", "_attend"]
    if names != expected:
        raise ValueError(f"Expected nine ordered union launches, got {names}")
    paths = ("row", *["control"] * 3, *["packed"] * 3, "control_wide", "packed_wide")
    return [f"{path}:{name}" for path, name in zip(paths, names)]


def hier_labels(names):
    expected = ["_mark", "_pack", "_attend", "_mark", "_pack3", "_hier_attend",
                "_attend", "_hier_attend", "_hier_attend"]
    if names != expected:
        raise ValueError(f"Expected nine ordered hierarchical launches, got {names}")
    arms = ["g4"] * 3 + ["p16"] * 3 + ["reorder", "s16", "p32"]
    return [f"{arm}:{name}" for arm, name in zip(arms, names)]


RELOAD_ORDER = ("g4", "reorder", "s16_zero", "reload_zero", "s16", "reload")
ALIGNED_ORDER = RELOAD_ORDER + ("g4_aligned", "aligned_zero", "aligned_only", "aligned")
V2_ORDER = ("g4_aligned", "g4_same", "v1_zero", "v2_zero", "v1", "v2")


def operator_labels(names, *, w64=False):
    from qsa_hybrid import V2_ARMS, W64_ARMS

    arms = W64_ARMS if w64 else V2_ARMS
    ends = {"v2": ("_pack3", "_hier_attend"), "w64": ("_regroup", "_pack_ordered", "_hier_attend")}
    expected = [("tail/base", "_sparse_gqa_prefill")]
    for arm in arms[1:]:
        expected.append((f"tail/{arm}", ends.get(arm, ("_attend",))[-1]))
    expected.append(("operator/base", "_sparse_gqa_prefill"))
    for arm in arms[1:]:
        end = ends.get(arm, ("_pack", "_attend"))
        for i, kernel in enumerate(("_finite", "_finite", "_finite", "_guard_mark", "_ordered_prefix", *end)):
            expected.append((f"operator/{arm}/{i}", kernel))
    if w64 and len(names) == len(expected) * 10:
        expected *= 10
    if names != [kernel for _, kernel in expected]:
        raise ValueError(f"Unexpected operator launch sequence: {names}")
    return [f"{arm}:{kernel}" for arm, kernel in expected]


def v2_labels(names):
    if names != ["_attend"] * 2 + ["_hier_attend"] * 4:
        raise ValueError("Expected six ordered V2 attention launches")
    return [f"{arm}:{name}" for arm, name in zip(V2_ORDER, names, strict=True)]


def reload_labels(names):
    order = RELOAD_ORDER if len(names) == 6 else ALIGNED_ORDER
    if names != ["_attend" if arm in ("g4", "reorder", "g4_aligned") else "_hier_attend"
                 for arm in order]:
        raise ValueError("Expected six or ten ordered query-reload attention launches")
    return [f"{arm}:{name}" for arm, name in zip(order, names)]


def adaptive_labels(names):
    stages = ("_mark", "_pack", "_attend")
    fused = ("_mark", "_pack3", "_hier_attend")
    expected = [*stages, *fused, *stages, *fused]
    if names != expected:
        raise ValueError(f"Expected twelve ordered adaptive launches, got {names}")
    arms = ["g4", "s16_fused", "g8_4k.early", "g8_4k.late"]
    return [f"{arms[i // 3]}:{name}" for i, name in enumerate(names)]


# Read-only format of the retired ten-arm experiment (notes/34).
LAZY_CONTROLS = {"s16_lazy": "s16_fused", "g8_4k_lazy": "g8_4k"}
LAZY_PROFILE = ("s16_fused", "s16_lazy", "g8_4k", "g8_4k_lazy")
LAZY_REPEATS = 40


def sass_counts(path, names):
    """Aggregate dynamic warp instructions; check launch order against the raw page."""
    launches = []
    col = None
    with path.open(newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            if row[0] == "Kernel Name":
                if len(launches) >= len(names) or row[1] != names[len(launches)]:
                    raise ValueError("Unexpected kernel in SASS")
                launches.append(dict(FMUL=0, HMMA=0, LDL=0, STL=0, BAR=0))
                col = None
            elif row[0] == "Address":
                col = row.index("Instructions Executed")
            elif row[0].startswith("0x"):
                if col is None or not launches:
                    raise ValueError("Missing SASS header")
                op = re.sub(r"^@!?\w+\s+", "", row[1].strip()).split(".")[0].split()[0]
                if op in launches[-1]:
                    launches[-1][op] += int(row[col].replace(",", ""))
    if len(launches) != len(names):
        raise ValueError(f"Incomplete {path.stem.split('-')[0]} SASS counters")
    return launches


def show_lazy_sass(path):
    launches = sass_counts(path, ["_hier_attend"] * len(LAZY_PROFILE))
    if any(not r["HMMA"] or not r["FMUL"] for r in launches):
        raise ValueError("Incomplete lazy SASS counters")
    totals = dict(zip(LAZY_PROFILE, launches))
    for name, counts in totals.items():
        print(name, "dynamic SASS", counts)
    for name, base in LAZY_CONTROLS.items():
        print(name, "vs", base, f"FMUL saved={1 - totals[name]['FMUL']/totals[base]['FMUL']:+.2%}")


def read_qsa_ncu(path, *, expected_launches=None):
    """Return labeled launches in order. NCU raw CSV starts with a units row."""
    peak = ".avg.pct_of_peak_sustained_elapsed"
    fields = {
        "duration_ms": "gpu__time_duration.sum",
        "HBM_GB/s": "dram__bytes.sum.per_second",
        "HBM_read_MB": "dram__bytes_read.sum", "HBM_write_MB": "dram__bytes_write.sum",
        "HBM_pct": "gpu__dram_throughput" + peak, "L1_hit_pct": "l1tex__t_sector_hit_rate.pct",
        "L2_hit_pct": "lts__t_sector_hit_rate.pct", "L2_pct": "lts__throughput" + peak,
        "L2_to_XBAR_pct": "lts__lts2xbar_cycles_active" + peak,
        "SM_pct": "sm__throughput" + peak, "tensor_pct": "sm__pipe_tensor_cycles_active" + peak,
        "registers": "launch__registers_per_thread", "reg_block_limit": "launch__occupancy_limit_registers",
        "smem_block_limit": "launch__occupancy_limit_shared_mem",
        "spill_requests": "derived__local_spilling_requests",
        "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
        "warps_per_SM": "sm__warps_active.avg.per_cycle_active",
        "eligible_per_scheduler": "smsp__warps_eligible.avg.per_cycle_active",
        "issue_active_pct": "smsp__issue_active.avg.pct_of_peak_sustained_active",
        "passes": "profiler__replayer_passes",
    }
    for reason in ("long_scoreboard", "wait", "short_scoreboard"):
        fields[reason + "_pct"] = f"smsp__warp_issue_stalled_{reason}_per_warp_active.pct"
    scale = {"duration_ms": 1e6, "HBM_GB/s": 1e9, "HBM_read_MB": 1e6, "HBM_write_MB": 1e6}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        units = next(reader)
        if [units[fields[k]] for k in scale] != ["ns", "byte/s", "byte", "byte"]:
            raise ValueError("Expected NCU raw CSV exported with --print-units base")
        for metric in ("lts__t_sectors.sum", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
                       "smsp__inst_executed.sum"):
            if metric in units:
                fields[metric] = metric
        launches = list(reader)
        if expected_launches is not None and len(launches) != expected_launches:
            raise ValueError(f"Expected {expected_launches} launches, got {len(launches)}")
        names = [row["Kernel Name"] for row in launches]
        if path.name == "union-raw.csv":
            names = union_labels(names)
        elif path.name == "hier-raw.csv":
            names = hier_labels(names)
        elif path.name == "reload-raw.csv":
            names = reload_labels(names)
        elif path.name == "v2-raw.csv":
            names = v2_labels(names)
        elif path.name == "operator-raw.csv":
            names = operator_labels(names)
        elif path.name == "w64-raw.csv":
            names = operator_labels(names, w64=True)
        elif path.name == "adaptive-raw.csv":
            names = adaptive_labels(names)
        elif path.name == "lazy-raw.csv":
            grids = [int(r["launch__grid_size"].replace(",", "")) for r in launches]
            if names != ["_hier_attend"] * 4 or grids != [7168, 7168, 6144, 6144]:
                raise ValueError("Expected two full S16 and two 4K-suffix S16 launches")
            names = list(LAZY_PROFILE)
        elif not set(names) <= {"_sparse_gqa_prefill", "_ordered_prefix"}:
            raise ValueError("Unexpected kernel in QSA profile")
    if not launches:
        raise ValueError("No QSA launches")
    for name, row in zip(names, launches, strict=True):
        values = {k: float(row[field].replace(",", "")) / scale.get(k, 1) for k, field in fields.items()}
        yield (name, row["Grid Size"], row["Block Size"]), values


def show_qsa_ncu(path, *, expected_launches=None):
    groups = defaultdict(list)
    for shape, row in read_qsa_ncu(path, expected_launches=expected_launches):
        groups[shape].append(row)
    for shape, rows in groups.items():
        print("kernel, grid, block:", *shape, "launches:", len(rows), "median [min, max]")
        for label in rows[0]:
            values = [row[label] for row in rows]
            print(f"{label:24} {median(values):8.3f} [{min(values):.3f}, {max(values):.3f}]")


def kernels(events):
    times = defaultdict(list)
    for event in events:
        if event.get("cat") == "kernel" and event.get("ph") == "X":
            times[event["name"]].append(float(event["dur"]) / 1000)
    return sorted(((sum(t), len(t), name) for name, t in times.items()), reverse=True)


def show_trace(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        rows = kernels(json.load(f)["traceEvents"])
    if not rows:
        raise SystemExit("No Kineto CUDA kernel events found")
    print("GPU kernel cumulative ms (not wall time), calls, kernel name:")
    for ms, count, name in rows[:20]:
        print(f"{ms:10.3f} {count:6d} {name[:160]}")


def prefill_stats(batch):
    """Match the pinned SM90 kernel sequence; never count unrelated ATen copies."""
    split = "fused_qkv_split_gdn_prefill_kernel"
    starts = [i for i, k in enumerate(batch) if k["name"] == split]
    sparse = [k for k in batch if k["name"] == "_sparse_gqa_prefill"]
    if len(starts) != 30 or len(sparse) != 10 or len({batch[i]["gridX"] for i in starts}) != 1:
        raise ValueError("Expected 30 GDN and 10 sparse layers in one Qwen4 prefill")
    gather = ("launch_clamp_scalar", "direct_copy_kernel", "compare_scalar",
              ("gpu_index_kernel", "vectorized_gather_kernel"), "FillFunctor", "where_kernel")
    scatter = ("FillFunctor", "where_kernel", "index_copy_kernel")
    cp = ("CPDeltaRuleTPrecompute", "CPDeltaRuleMNPrecompute",
          "CPDeltaRuleFixup", "CPDeltaRulePrefill")
    prefix = (split, "fused_gdn_gating", "l2norm_fwd", "l2norm_fwd", "exp_kernel_cuda")
    core_at = len(prefix) + len(gather) + 1
    if starts[0] + core_at >= len(batch):
        raise ValueError("Missing FlashInfer prefill kernels")
    core = cp if "CPDeltaRule" in batch[starts[0] + core_at]["name"] else ("FullyFusedDeltaRule",)
    pattern = (*prefix, *gather, "direct_copy_kernel", *core, *scatter)

    def duration(rows):
        return sum(k["end"] - k["start"] for k in rows)

    pool_ns = core_ns = gdn_ns = 0
    for i in starts:
        block = batch[i:i + len(pattern)]
        for k, match in zip(block, pattern, strict=True):
            options = (match,) if isinstance(match, str) else match
            if not any(part in k["name"] for part in options):
                raise ValueError(f"Unexpected GDN sequence at {k['start']}: {k['name'][:100]}")
        # The cast of cu_seqlens between gather and FlashInfer is not state I/O.
        pool_ns += duration(block[len(prefix):core_at - 1]) + duration(block[-len(scatter):])
        core_ns += duration(block[core_at:-len(scatter)])
        gdn_ns += duration(block)
    return dict(seqs=batch[0]["gridX"], tokens=batch[starts[0]]["gridX"],
                mode="CP" if core == cp else "native",
                span_ms=(batch[-1]["end"] - batch[0]["start"]) / 1e6,
                gdn_ms=gdn_ns / 1e6, core_ms=core_ns / 1e6,
                pool_ms=pool_ns / 1e6, sparse_ms=duration(sparse) / 1e6)


def show_nsys(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    # Breakable CUDA graphs have multiple launch IDs per forward. Use same-stream
    # position setup through greedy sampling, skipping decode-only graph launches.
    query = """
        SELECT k.start, k.end, k.gridX, k.globalPid, k.streamId, s.value AS name
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.demangledName
        ORDER BY k.start
    """
    batch, rows = [], []
    try:
        for k in db.execute(query):
            if k["name"] == "compute_position_kernel":
                if batch:
                    raise ValueError("Overlapping or incomplete prefill")
                stream = k["globalPid"], k["streamId"]
                batch.append(k)
            elif batch and stream == (k["globalPid"], k["streamId"]):
                batch.append(k)
                if "::argmax_finalize_kernel" in k["name"]:
                    rows.append(prefill_stats(batch))
                    batch = []
    finally:
        db.close()
    if batch or not rows:
        raise ValueError("Missing or incomplete Qwen4 prefill; capture CUDA graph nodes")
    for row in rows:
        print(json.dumps(row))


def show_replay(samples, logits, layers):
    by_step = {r["case"]: r for r in logits if r["step"] == 0}
    by_layer = defaultdict(list)
    for row in layers:
        by_layer[row["case"]].append(row)
    groups = defaultdict(list)
    cases = {r["case"] for r in samples}
    if len(cases) != len(samples) or cases != set(by_step) or cases != set(by_layer):
        raise ValueError("Mismatched replay records")
    for sample in samples:
        case = sample["case"]
        calls = by_layer[case]
        if (len(calls) != 10 or len({r["layer"] for r in calls}) != 10
                or any(r["paired_checked"] != sample["paired"] for r in calls)):
            raise ValueError("Incomplete layer coverage")
        first = next((r for r in calls if not r["order_equal"]), None)
        groups[sample["frozen"], sample["paired"]].append((sample, by_step[case], first))
    for (frozen, paired), trials in sorted(groups.items()):
        print("frozen" if frozen else "fresh", "paired" if paired else "base",
              "pairs", len(trials), "exact_logits", sum(b["exact"] for a, b, c in trials),
              "same_first", sum(a["ref"] == a["tested"] for a, b, c in trials),
              "KL median", round(median(b["kl"] for a, b, c in trials), 7),
              "first index diff order-only", sum(c is not None and c["set_equal"] for a, b, c in trials),
              "first index diff set", sum(c is not None and not c["set_equal"] for a, b, c in trials))


def hier_windows(row):
    """G4 vs paired score cells by absolute query position, not elapsed time."""
    blocks, pairs = row["blocks"], row["pairs"]
    if row["n"] != 16384 or len(blocks) != 3584 or len(pairs) != len(blocks):
        raise ValueError("Expected 16K input with G4 tiles after the 2048-row prefix")
    start = 2048
    windows = {}
    for end in (4096, 8192, 12288, 16384):
        tiles = slice((start - 2048) // 4, (end - 2048) // 4)
        steps = sum((b + 7) // 8 for b in blocks[tiles])
        private = sum(p // 4 for p in pairs[tiles])
        # Every four consecutive rows have 4 * 2048 full tokens plus 1+2+3+0.
        useful = ((end - start) // 4) * (4 * 2048 + 6)
        cells = steps * 4 * 32
        saved = private * 2 * 32
        windows[start, end] = (useful / cells, useful / (cells - saved), saved / cells)
        start = end
    return windows


def show_hier(path, *, real=False):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if real:
        expected = [(i, n, layer) for i, n in enumerate((4096, 4096, 16384, 16384))
                    for layer in (3, 39)]
        if sorted((r["case"], r["n"], r["layer"]) for r in records) != expected:
            raise ValueError("Incomplete hierarchical layer matrix")
        names = ["g8", "reorder", "p16", "s16", "p32"]
        if any("fused" in r["medians"]["build"] or "s16_fused" in r["medians"]["full"]
               for r in records):
            names.extend(("p16_fused", "s16_fused"))
        if any(set(r["medians"]["full"]) != {"g4", *names} for r in records):
            raise ValueError("Inconsistent hierarchical variants across layers")
    print("Hierarchical sparse tail, ms incl. build vs packed G4 (not TTFT)")
    for row in records:
        t = row["medians"]
        saved = row["work"]["16"]["saved_fraction"]
        useful = row["useful"]
        print("case", row["case"], row["n"], "layer", row["layer"],
              f"p16 cells saved={saved:.2%} useful={useful:.2%}->{useful/(1-saved):.2%}",
              f"build G4={t['build']['g4']:.4f} hier={t['build']['hier']:.4f}"
              + (f" fused={t['build']['fused']:.4f}" if "fused" in t["build"] else ""))
        for name in t["full"]:
            check = row["checks"][name]
            time = t["full"][name]
            print(f"  {name:7} full={time:.4f} change={time/t['full']['g4']-1:+.2%}",
                  f"attention={t['attention'][name]:.4f} regs={check['registers']}",
                  f"spills={check['spills']} smem={check['shared_bytes']}",
                  f"fp32_max={check['fp32']['max_abs']:.3g} row_l2={check['vs_row']['rel_l2']:.3g}")
    if real:
        for n in (4096, 16384):
            subset = [r["medians"]["full"] for r in records if r["n"] == n]
            for name in names:
                gains = [1 - t[name] / t["g4"] for t in subset]
                print(n, name, f"paired time saved vs G4={median(gains):+.2%}",
                      f"[{min(gains):+.2%}, {max(gains):+.2%}]")
        windows = [hier_windows(r) for r in records if r["n"] == 16384]
        for span in windows[0]:
            before, after, saved = (median(col) for col in zip(*(w[span] for w in windows)))
            print(f"16K q[{span[0]}:{span[1]}] median useful={before:.2%}->{after:.2%}",
                  f"score cells saved={saved:.2%} (not time)")


def show_operator(path, *, real=False, w64=False):
    from qsa_adaptive import LAYERS
    from qsa_hybrid import V2_ARMS, W64_ARMS

    arms = W64_ARMS if w64 else V2_ARMS
    pairs = (("base", "v2"), ("base", "w64"), ("v2", "w64")) if w64 else (
        ("base", "packed"), ("base", "g4_aligned"), ("base", "v2"),
        ("packed", "g4_aligned"), ("g4_aligned", "v2"))

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or any(r["n"] != 16384 for r in rows):
        raise ValueError("Expected 16K operator results")
    if real and sorted((r["case"], r["layer"]) for r in rows) != [
            (case, layer) for case in (2, 3) for layer in LAYERS]:
        raise ValueError("Incomplete operator layer matrix")
    for r in rows:
        if set(r["checks"]) != set(arms) or not all(
                c["prefix_bitwise"] is True and c["tail_bitwise"] is True for c in r["checks"].values()):
            raise ValueError("Missing operator output checks")
        if w64:
            search = r["ms"]["search"]["w64"]
            if (len(search) != 36 or not all(math.isfinite(t) and t > 0 for t in search)
                    or median(search) != r["medians"]["search"]["w64"]
                    or any(not r["checks"][a]["work"] for a in arms[1:])):
                raise ValueError("Missing W64 search samples or table checks")
    for stage in ("attention", "operator"):
        times = []
        for r in rows:
            ms = r["ms"][stage]
            if set(ms) != set(arms) or any(
                    len(v) != 36 or not all(math.isfinite(t) and t > 0 for t in v) for v in ms.values()):
                raise ValueError(f"Incomplete operator samples: {stage}")
            times.append({arm: median(ms[arm]) for arm in arms})
            if times[-1] != r["medians"][stage]:
                raise ValueError(f"Wrong operator medians: {stage}")
        print(stage, "paired layer comparisons (not TTFT)")
        for base, candidate in pairs:
            gains = [1 - t[candidate] / t[base] for t in times]
            ratios = [t[base] / t[candidate] for t in times]
            print(candidate, "vs", base, f"{median(ratios):.4f}x saved={median(gains):+.2%}",
                  f"min={min(gains):+.2%} wins={sum(g > 0 for g in gains)}/{len(rows)}")
        for case in dict.fromkeys(r["case"] for r in rows):
            sums = {arm: sum(t[arm] for r, t in zip(rows, times) if r["case"] == case) for arm in arms}
            print(case, "layer median sums (ms)", sums, f"base/v2={sums['base']/sums['v2']:.4f}x",
                  f"v2/w64={sums['v2']/sums['w64']:.4f}x" if w64 else "")


def show_reload(path, *, real=False):
    from qsa_adaptive import LAYERS

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or any(r["n"] != 16384 for r in rows):
        raise ValueError("Expected 16K query-reload results")
    if real and sorted((r["case"], r["layer"]) for r in rows) != [
            (case, layer) for case in (2, 3) for layer in LAYERS]:
        raise ValueError("Incomplete reload layer matrix")
    v2 = path.name == "v2.jsonl"
    aligned = not v2 and "aligned" in rows[0]["checks"]
    if v2:
        order = V2_ORDER
        full = ("g4_aligned", "v1", "v2")
        bitwise = ("v1_zero", "v2_zero", "v2")
    else:
        order = ALIGNED_ORDER if aligned else RELOAD_ORDER
        full = [arm for arm in order if arm != "reorder" and not arm.endswith("_zero")]
        bitwise = [arm for arm in order if arm not in ("reorder", "s16", "g4")]
    for r in rows:
        if set(r["checks"]) != set(order) or not all(
                r["checks"][name]["bitwise"] is True for name in bitwise):
            raise ValueError("Missing bitwise query-reload checks")
        for stage, names in (("full", full), ("attention", order)):
            repeats = 40 if aligned and stage == "attention" else 36
            if set(r["ms"][stage]) != set(names) or set(r["medians"][stage]) != set(names):
                raise ValueError(f"Incomplete {stage} reload variants")
            for name in names:
                values = r["ms"][stage][name]
                if (len(values) != repeats or not all(math.isfinite(t) and t > 0 for t in values)
                        or median(values) != r["medians"][stage][name]):
                    raise ValueError(f"Invalid reload samples: {stage}/{name}")
        print(r["case"], r["layer"], f"private={2*r['work']['saved_fraction']:.2%}", r["medians"])
    print("16K paired time saved (full includes fused build, not TTFT)")
    if v2:
        comparisons = [("attention", "g4_same", "g4_aligned"), ("attention", "v1_zero", "g4_same"),
                       ("attention", "v2_zero", "g4_same"), ("attention", "v2_zero", "v1_zero"),
                       ("attention", "v2", "v1"), ("attention", "v2", "g4_aligned"),
                       ("full", "v1", "g4_aligned"), ("full", "v2", "v1"),
                       ("full", "v2", "g4_aligned")]
    else:
        comparisons = [("attention", "s16_zero", "reorder"), ("attention", "reload_zero", "reorder"),
                       ("attention", "reload_zero", "s16_zero"), ("attention", "reload", "s16"),
                       ("full", "reload", "s16"), ("full", "reload", "g4")]
    if aligned:
        comparisons.extend([("attention", "aligned_zero", "reorder"), ("full", "g4_aligned", "g4"),
                            ("full", "aligned_only", "s16"), ("full", "aligned", "aligned_only"),
                            ("full", "aligned", "s16"), ("full", "aligned", "g4"),
                            ("full", "aligned", "g4_aligned")])
    for stage, candidate, base in comparisons:
        gains = [1 - r["medians"][stage][candidate] / r["medians"][stage][base] for r in rows]
        print(stage, candidate, "vs", base, f"{median(gains):+.2%}",
              f"min={min(gains):+.2%} wins={sum(x > 0 for x in gains)}/{len(gains)}")
        if v2 and real and stage == "full" and candidate == "v2":
            for case in (2, 3):
                subset = [gain for r, gain in zip(rows, gains) if r["case"] == case]
                print(f"  case {case}: {median(subset):+.2%} wins={sum(x > 0 for x in subset)}/{len(subset)}")


def show_adaptive(path, *, real=False, lazy=False):
    from qsa_adaptive import LAYERS, LENGTH, PRIMARY, REPEATS, SCHEDULES, SPLITS, UNIFORM

    controls = LAZY_CONTROLS if lazy else {}
    names = (*SCHEDULES, *controls)
    repeats = LAZY_REPEATS if lazy else REPEATS
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or any(r["n"] != LENGTH for r in rows):
        raise ValueError("Adaptive results require 16K inputs only")
    if real and sorted((r["case"], r["layer"]) for r in rows) != [
            (case, layer) for case in (2, 3) for layer in LAYERS]:
        raise ValueError("Incomplete adaptive layer matrix")
    boundaries = {i for split in SPLITS for i in range(split - 8, split + 8)}
    for r in rows:
        if not boundaries.issubset(r["samples"]) or r["checks"].keys() != set(names):
            raise ValueError("Incomplete adaptive checks")
        for name, check in r["checks"].items():
            if name not in UNIFORM and check["split_bitwise"] is not True:
                raise ValueError(f"Missing bitwise split check for {name}")
            if name in controls:
                s = check["rescale"]
                if not 0 <= s["skipped"] <= s["private_rounds"] <= s["all_rounds"]:
                    raise ValueError("Invalid lazy rescale counts")
                if r["work"][name] != r["work"][controls[name]]:
                    raise ValueError("Lazy rescale changed the KV or score schedule")
        for stage in ("full", "build", "attention"):
            times = r["medians"][stage]
            if times.keys() != set(names) or r["ms"][stage].keys() != set(names):
                raise ValueError("Incomplete adaptive variants")
            for name, value in times.items():
                ms = r["ms"][stage][name]
                if (len(ms) != repeats or any(not math.isfinite(x) or x <= 0 for x in ms)
                        or median(ms) != value):
                    raise ValueError(f"Invalid adaptive samples: {stage}/{name}")

    print("16K adaptive sparse tail, ms incl. build (not TTFT), primary:", PRIMARY)
    for r in rows:
        t = r["medians"]["full"]
        print("case", r["case"], "layer", r["layer"],
              " ".join(f"{name}={t[name]:.4f}" for name in names),
              f"vs s16_fused={1-t[PRIMARY]/t['s16_fused']:+.2%}")
        for name, base in controls.items():
            counts = r["checks"][name]["rescale"]
            saved, private = counts["skipped"], counts["private_rounds"]
            ratio = f"{saved/private:.2%}" if private else "n/a"
            print(" ", name, f"vs {base}={1-t[name]/t[base]:+.2%}",
                  f"skipped={saved}/{private} ({ratio} of private rounds)",
                  "S16 resources", r["checks"][name]["s16_kernel"])
    if not real:
        return
    full = [r["medians"]["full"] for r in rows]
    work = [r["work"] for r in rows]
    for name in names:
        gains = []
        baselines = ["g4", "s16_fused"]
        if name in controls and controls[name] not in baselines:
            baselines.append(controls[name])
        for base in baselines:
            savings = [1 - t[name] / t[base] for t in full]
            gains.append(f"vs {base}={median(savings):+.2%} [{min(savings):+.2%}, {max(savings):+.2%}]"
                         f" wins={sum(x > 0 for x in savings)}/{len(rows)}")
        build = median(r["medians"]["build"][name] for r in rows)
        attend = median(r["medians"]["attention"][name] for r in rows)
        cells = median(1 - w[name]["score_cells"] / w["g4"]["score_cells"] for w in work)
        slots = median(1 - w[name]["kv_slots"] / w["g4"]["kv_slots"] for w in work)
        print(name, "paired time saved", *gains, f"build={build:.4f} attention={attend:.4f}",
              f"vs G4: score cells saved={cells:+.2%} logical KV slots saved={slots:+.2%}")
    for case in (2, 3):
        times = [r["medians"]["full"] for r in rows if r["case"] == case]
        for name, base in {PRIMARY: "s16_fused", **controls}.items():
            print("case", case, name, f"paired time saved vs {base}",
                  f"{median(1 - t[name] / t[base] for t in times):+.2%}")
    for name, base in controls.items():
        attention = [r["medians"]["attention"] for r in rows]
        checks = [r["checks"][name]["rescale"] for r in rows]
        total = sum(c["private_rounds"] for c in checks)
        saved = sum(c["skipped"] for c in checks)
        print(name, f"vs {base} attention={median(1-t[name]/t[base] for t in attention):+.2%}",
              f"skipped={saved}/{total} private CTA rounds (all layers)")


def show_union(path):
    print("Sparse tail only: row vs full (build + attention), not TTFT")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for row in records:
        t = row["medians"]
        if "packed_full" in t:
            print("case", row["case"], row["n"], "layer", row["layer"], "G", row["rows"],
                  f"reuse={row['logical_reuse']:.2f} useful={row['useful']:.1%}",
                  f"row={t['row']:.4f} ms workspace_MiB={row['workspace_bytes']/2**20:.3f}"
                  f"->{row['packed_workspace_bytes']/2**20:.3f}")
            for layout in ("", "packed_"):
                for width in ("", "wide_"):
                    prefix = layout + width
                    name = prefix + "full"
                    check = row["checks"][name]
                    print(" ", name, f"warps={check['warps']} regs={check['registers']} spills={check['spills']}",
                          f"build={t[layout+'build']:.4f} attention={t[prefix+'attention']:.4f}",
                          f"full={t[name]:.4f} ms speedup={t['row']/t[name]:.3f}x",
                          f"max_abs_vs_fp32={check['fp32']['max_abs']:.3g}")
            print(f"  layout gain normal={t['full']/t['packed_full']:.3f}x"
                  f" wide={t['wide_full']/t['packed_wide_full']:.3f}x")
            continue
        print("case", row["case"], row["n"], "layer", row["layer"], "G", row["rows"],
              f"reuse={row['logical_reuse']:.2f} useful={row['useful']:.1%}",
              f"row={t['row']:.4f} build={t['build']:.4f} attention={t['attention']:.4f}",
              f"full={t['full']:.4f} ms speedup={t['row']/t['full']:.3f}x",
              f"max_abs_vs_fp32={row['fp32']['max_abs']:.3g}")
    if len(records) == 24 and all("packed_full" in row["medians"] for row in records):
        summarize_union(records)


def summarize_union(records):
    """Pair paths within a prompt and layer before aggregating across them."""
    expected = sorted((i, n, layer, g) for i, n in enumerate((4096, 4096, 16384, 16384))
                      for layer in (3, 39) for g in (2, 4, 8))
    if sorted((r["case"], r["n"], r["layer"], r["rows"]) for r in records) != expected:
        raise ValueError("Missing or duplicate real-layer union measurements")
    print("Tail medians across four prompt/layer pairs per length, including preparation")
    for n in (4096, 16384):
        for g in (2, 4, 8):
            subset = [r for r in records if (r["n"], r["rows"]) == (n, g)]
            times = [r["medians"] for r in subset]
            speeds = [t["row"] / t["packed_full"] for t in times]
            gain = median(t["full"] / t["packed_full"] for t in times)
            wide = median(t["packed_wide_full"] / t["packed_full"] for t in times)
            print(n, "G", g, f"useful={median(r['useful'] for r in subset):.1%}",
                  f"row={median(t['row'] for t in times):.4f}",
                  f"control={median(t['full'] for t in times):.4f}",
                  f"packed={median(t['packed_full'] for t in times):.4f} ms",
                  f"speedup={median(speeds):.3f}x [{min(speeds):.3f}, {max(speeds):.3f}]",
                  f"control/packed={gain:.3f}x wide/normal={wide:.3f}x")
    print("Worst relative L2 vs original:", max(check["vs_row"]["rel_l2"]
                                                for r in records for check in r["checks"].values()))
    print("G=4 vs G=8 (packed, regular warp count); J counts 32-key steps per KV head")
    grouped = {(r["case"], r["layer"], r["rows"]): r for r in records}
    for case in range(4):
        for layer in (3, 39):
            pair = [grouped[case, layer, g] for g in (4, 8)]
            j4, j8 = [sum((b + 7) // 8 for b in r["blocks"]) for r in pair]
            t4, t8 = [r["medians"]["packed_full"] for r in pair]
            print("case", case, "layer", layer, "J4", j4, "J8", j8,
                  f"J4/J8={j4/j8:.4f} T4/T8={t4/t8:.4f} winner={4 if t4 < t8 else 8}")


def show_columns(path):
    record = json.loads(path.read_text())
    times = record["medians"]
    print("Captured layer, packed full tail only:", record["case"], "row", times["row"], "ms")
    for key, check in record["checks"].items():
        print(key, f"{times[key]:.4f} ms speedup={times['row']/times[key]:.3f}x",
              f"regs={check['registers']} spills={check['spills']} shared={check['shared_bytes']}",
              f"rel_l2={check['vs_row']['rel_l2']:.5g}")


def show_service(run, rounds, *, v2=False, w64=False):
    from qsa_hybrid import READ_PEAK, RESET_PEAK, SERVING_ARMS, V2_ARMS, W64_ARMS

    arms = W64_ARMS if w64 else V2_ARMS if v2 else SERVING_ARMS

    def read(name):
        return [json.loads(line) for line in (run / f"{name}.jsonl").read_text().splitlines()]

    def keyed(rows, fields, expected):
        items = {tuple(row[k] for k in fields): row for row in rows}
        if len(items) != len(rows) or items.keys() != set(expected):
            raise ValueError(f"Incomplete or duplicate service records: {fields}")
        return items

    sizes = (16384,) if v2 or w64 else (4096, 16384)
    shapes = [(16384, 1)] if v2 or w64 else [(4096, 1), (16384, 1), (4096, 4)]
    cases = [(n, c, i, arm) for n, c in shapes for i in range(rounds) for arm in arms]
    bench = keyed(read("ab"), ("length", "concurrency", "round", "variant"), cases)
    if (v2 or w64) and (rounds not in ((6, 12) if w64 else (4, 8)) or any(
            row["layers"] != [80, 0, 0, 0] or row["completed"] != 5 for row in bench.values())):
        raise ValueError("Incomplete 16K single-request coverage")
    for n, c in shapes:
        for arm in arms:
            ms = [bench[n, c, i, arm]["median_ttft_ms"] for i in range(rounds)]
            delta = []
            for ref in arms[:-1]:
                paired = [100 * (x / bench[n, c, i, ref]["median_ttft_ms"] - 1) for i, x in enumerate(ms)]
                delta.append(f"vs {ref} {median(paired):+.2f}% ({sum(x < 0 for x in paired)}/{rounds} faster)")
            print("TTFT", n, c, arm, f"{median(ms):.3f} ms", *delta)

    if w64:
        prompt = keyed(read("prompt_ttft"), ("case", "round", "variant"),
                       [(k, i, arm) for k in (2, 3) for i in range(rounds) for arm in arms])
        if any(r["first_tokens"] != 1 or r["layers"] != [10, 0, 0, 0]
               or not math.isfinite(r["ttft_ms"]) or r["ttft_ms"] <= 0 for r in prompt.values()):
            raise ValueError("Invalid streaming TTFT coverage")
        for k in (2, 3):
            ms = {arm: median(prompt[k, i, arm]["ttft_ms"] for i in range(rounds)) for arm in arms}
            print("TTFT matched prompt", k, "ms", ms)

    fixed = read("fixed")
    quality = read("quality")
    keyed(fixed, ("n", "seed", "variant"),
          [(n, s, arm) for n in sizes for s in (42, 2) for arm in arms[1:]])
    keyed(quality, ("length", "seed", "variant"),
          [(n, s, arm) for n in sizes for s in (42, 43, 0, 1, 2, 3) for arm in arms])
    logits = keyed(read("logits"), ("case", "step"),
                   [(r["case"], i) for r in fixed + quality for i in range(r.get("steps", 1))])
    layers = read("service_layers")
    keyed(layers, ("case", "variant", "n", "layer"),
          [(r["case"], r["variant"], r["n"], layer) for r in fixed for layer in range(3, 40, 4)])
    if (v2 or w64) and any(r.get("standalone_bitwise") is not True for r in layers
                          if r["variant"] in ("g4_aligned", "v2", "w64")):
        raise ValueError("Missing standalone tail check")
    for arm in arms[1:]:
        first = [logits[r["case"], 0] for r in fixed if r["variant"] == arm]
        errors = [r["rel_l2"] for r in layers if r["variant"] == arm]
        print("fixed", arm, "top1", sum(x["top1"] for x in first), f"/{len(first)} exact",
              sum(x["exact"] for x in first), f"/{len(first)} max KL", max(x["kl"] for x in first),
              "max layer rel_L2", max(errors))
    for arm in arms:
        tests = [r for r in quality if r["variant"] == arm]
        retrieval = [r for r in tests if "target" in r]
        if len(retrieval) != 4 * len(sizes):
            raise ValueError("Missing retrieval targets")
        # Once greedy paths diverge, their later logits condition on different text.
        kl = [logits[r["case"], i]["kl"] for r in tests
              for i in range(min(r["common"] + 1, r["steps"]))]
        hits = [sum(bool(re.match(r"\s*" + re.escape(r["target"]) + r"\b", r[key], re.I))
                    for r in retrieval) for key in ("base_text", "test_text")]
        print("greedy", arm, "first", sum(r["common"] > 0 for r in tests), f"/{len(tests)} all",
              sum(r["common"] == r["steps"] for r in tests), f"/{len(tests)} retrieval base/test", hits, f"/{len(retrieval)}",
              "median common", median(r["common"] for r in tests), "max shared-context KL", max(kl))

    mem = keyed(read("memory_cases"), ("n", "rep", "variant"),
                [(n, i, arm) for n in sizes for i in range(3) for arm in arms])
    samples = keyed(read("memory"), ("case", "stage"),
                    [(r["case"], s) for r in mem.values() for s in (RESET_PEAK, READ_PEAK)])
    local = read("layer_memory")
    keyed(local, ("case", "variant", "layer"),
          [(r["case"], r["variant"], layer) for r in mem.values() for layer in range(3, 40, 4)])
    for n in sizes:
        for arm in arms:
            ids = [mem[n, i, arm]["case"] for i in range(3)]
            peaks = [samples[i, READ_PEAK] for i in ids]
            increments = [samples[i, READ_PEAK]["peak_allocated"] - samples[i, RESET_PEAK]["allocated"]
                          for i in ids]
            usage = [r for r in local if r["case"] in ids and r["variant"] == arm]
            if len(usage) != 30:
                raise ValueError("Missing per-layer memory samples")
            print("MiB", n, arm, "prefill peak allocated/reserved, increase, QSA extra excluding output:",
                  *(round(x / 2**20, 3) for x in (
                      max(r["peak_allocated"] for r in peaks), max(r["peak_reserved"] for r in peaks),
                      max(increments), max(r["additional"] - r["output"] for r in usage))))


def show_hybrid(run):
    def load(name):
        return [json.loads(line) for line in (run / f"{name}.jsonl").read_text().splitlines()]

    rows = load("indices")
    print("index rows", sum(r["checked"] for r in rows), "mismatches", sum(r["mismatches"] for r in rows))
    if (run / "union.jsonl").exists():
        show_union(run / "union.jsonl")
    if (run / "canonical.jsonl").exists():
        for row in load("canonical"):
            times = row["medians"]
            print("case", row["case"], row["n"], "layer", row["layer"],
                  f"base {times['base']:.4f} ms", "changed", row["changed"], "rel_l2", row["rel_l2"])
            for key in ("presorted", "inclusive"):
                print(" ", key, f"{times[key]:.4f} ms {100 * (times[key] / times['base'] - 1):+.2f}%")
    if (run / "topk.jsonl").exists():
        groups = defaultdict(list)
        for row in load("topk"):
            groups[row["case"]].append(row)
        for case, chunks in groups.items():
            fields = ("rows", "order_only", "changed_set", "tied", "changed_untied", "wrong_score")
            print("fixed scores, case", case, {k: sum(r[k] for r in chunks) for k in fields})
    if (run / "replay.jsonl").exists():
        show_replay(load("replay"), load("logits"), load("index_replay"))
    if (run / "reuse.jsonl").exists():
        bins = defaultdict(list)
        for r in load("reuse"):
            group = "ids" if r["case"] < 2 else "lookup"
            bins[r["n"], r["start"], group, r["distance"]].append(r)
        for key, samples in sorted(bins.items()):
            count = sum(r["pairs"] for r in samples)
            stats = {name: round(100 * sum(r[name] for r in samples) / (count * scale), 3)
                     for name, scale in (("shared", 512), ("aligned", 512), ("same_tile", 128),
                                         ("same_set", 1), ("same_order", 1))}
            print(*key, "pairs", count, "min ordered prefix", min(r["ordered"] for r in samples), stats)
    if (run / "shadow.jsonl").exists():
        layers = load("shadow")
        if (run / "fallback.jsonl").exists():
            for path, records in [("active", layers), ("fallback", load("fallback"))]:
                shapes = defaultdict(list)
                for r in records:
                    shapes[tuple(r["lengths"])].append(r["layer"])
                for shape, calls in sorted(shapes.items()):
                    print(path, shape, "calls", len(calls), "distinct layers", len(set(calls)))
        print("shadow tail equal", sum(r["tail_equal"] for r in layers), "/", len(layers))
        if "bitwise" in layers[0]:
            print("bitwise equal all output", sum(r["bitwise"] for r in layers), "/", len(layers))
        for key in (("paired",) if "paired" in layers[0] else ("default", "rounded")):
            errs = [r[key]["rel_l2"] for r in layers]
            print(f"{key} prefix rel_l2 median={median(errs):.6f} max={max(errs):.6f}")
    if (run / "quality.jsonl").exists():
        # Later decode steps may be conditioned on different tokens. First-step
        # logits, unlike the whole continuation, always share identical inputs.
        first = {r["case"]: r for r in load("logits") if r["step"] == 0}
        cases = defaultdict(list)
        for r in load("quality"):
            group = "lookup" if r.get("target") else ("fallback" if r["length"] < 2048 else "ids")
            cases[group, "AB" if r["candidate"] else "AA"].append(r)
        for key, samples in sorted(cases.items()):
            metrics = [first[r["case"]] for r in samples]
            print(*key, "pairs", len(samples), "same_first", sum(r["common"] > 0 for r in samples),
                  "same_all", sum(r["common"] == r["steps"] for r in samples),
                  "first_rel_l2", round(median(r["rel_l2"] for r in metrics), 6),
                  "first_KL", round(median(r["kl"] for r in metrics), 6))
            if key[0] == "lookup":
                for field in ("base_text", "test_text"):
                    print(" ", field, "correct first word",
                          sum(r[field].strip().split(".")[0] == r["target"] for r in samples))
    if (run / "ab.jsonl").exists():
        pairs = defaultdict(dict)
        for row in load("ab"):
            pairs[row["length"], row["concurrency"], row["round"]][row["variant"]] = row
        groups = defaultdict(list)
        for (length, concurrency, _), pair in sorted(pairs.items()):
            groups[length, concurrency].append((pair["base"], pair["hybrid"]))
        for shape, trials in groups.items():
            print(*shape, "pairs", len(trials), "same batch histogram",
                  sum(a["layers"] == b["layers"] for a, b in trials))
            for key in ("median_ttft_ms", "p95_ttft_ms", "median_e2e_ms", "output_throughput"):
                base, hybrid = zip(*[(a[key], b[key]) for a, b in trials])
                changes = [100 * (b / a - 1) for a, b in zip(base, hybrid)]
                print(f"  {key}: {median(base):.3f} -> {median(hybrid):.3f}, "
                      f"paired {median(changes):+.2f}% [{min(changes):+.2f}, {max(changes):+.2f}]")


def show_tail(path):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    reference = {(r["batch"], r["length"], r["seed"]): r["median_ms"]
                 for r in rows if r["variant"] == "original" and "median_ms" in r}
    groups = defaultdict(list)
    for row in rows:
        groups[row["variant"]].append(row)
    for name, group in groups.items():
        print(name, "bitwise", sum(r["bitwise"] for r in group), "/", len(group),
              "max_rel_l2", max(r.get("rel_l2", 0) for r in group))
        shapes = defaultdict(list)
        for r in group:
            if "median_ms" in r:
                shapes[r["batch"], r["length"]].append(r)
        for shape, trials in shapes.items():
            times = [r["median_ms"] for r in trials]
            diff = [100 * (r["median_ms"] / reference[(*shape, r["seed"])] - 1) for r in trials]
            print(" ", *shape, f"{median(times):.4f} ms {median(diff):+.2f}% [{min(diff):+.2f}, {max(diff):+.2f}]",
                  "regs/spills", sorted({(r["registers"], r["spills"]) for r in trials}))


def show_regroup(run):
    groups = defaultdict(list)
    seen = None
    for path in (run / "first.jsonl", run / "repeat.jsonl"):
        keys = set()
        for row in map(json.loads, path.read_text().splitlines()):
            key = row["case"], row["run"]
            if key in keys:
                raise ValueError(f"Duplicate capture in {path}: {key}")
            keys.add(key)
            for arms in row["ms"].values():
                if any(len(samples) != row["repeats"] for samples in arms.values()):
                    raise ValueError(f"Incomplete timings in {path}: {key}")
            groups[row["case"]].append({
                stage: {name: median(times) for name, times in arms.items()}
                for stage, arms in row["ms"].items()})
        if not keys or (seen is not None and keys != seen):
            raise ValueError("Missing or mismatched regroup captures")
        seen = keys
    for case, samples in sorted(groups.items()):
        print(case, len(samples), "capture runs; positive means less time vs V2")
        for stage in ("operator", "full", "fixed", "attention", "build", "search"):
            data = [s[stage] for s in samples]
            print(" ", stage, "ms", *(f"{k}={median(d[k] for d in data):.4f}" for k in data[0]))
            if stage != "search":
                for arm in ("w64", "w128"):
                    pct = [100 * (1 - d[arm] / d["v2"]) for d in data]
                    print(f"    {arm} {median(pct):+.2f}% [{min(pct):+.2f}, {max(pct):+.2f}]")


def show_fusion(path, *, real=None):
    from qsa_adaptive import LAYERS

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if real is None:
        real = not rows or rows[0]["run"] != "synthetic"
    arms = ("v2", "w64", "w64_fused")
    cases = ({f"case{c}": [f"case{c}-layer{l}" for l in LAYERS] for c in (2, 3)}
             if real else {"synthetic": ["synthetic-independent"]})
    keys = [(r["case"], r["reverse"]) for r in rows]
    if sorted(keys) != sorted((c, d) for names in cases.values() for c in names for d in (False, True)):
        raise ValueError("Expected complete paired fusion runs")
    repeats = rows[0]["repeats"]
    if repeats < 6 or repeats % 6 or len({(r["run"], r["gpu"], r["repeats"]) for r in rows}) != 1:
        raise ValueError("Mismatched fusion inputs")
    stages = ("search_pack", "build", "full", "operator")
    for r in rows:
        checks = r["checks"]["w64_fused"]
        if (checks.get("table_bitwise") is not True or checks.get("output_bitwise") is not True
                or checks["work"] != r["checks"]["w64"]["work"]):
            raise ValueError("Missing or mismatched fusion checks")
        for stage in stages:
            ms = r["ms"][stage]
            expected = arms[1:] if stage == "search_pack" else arms
            if (tuple(ms) != (expected[::-1] if r["reverse"] else expected)
                    or any(len(v) != r["repeats"] or not all(math.isfinite(t) and t > 0 for t in v)
                           for v in ms.values())
                    or {a: median(v) for a, v in ms.items()} != r["medians"][stage]):
                raise ValueError(f"Invalid fusion samples: {stage}")
    for case, names in cases.items():
        print(case, "layer sums in ms, positive = time saved by fusion (not TTFT)")
        for stage in stages:
            group = [r for r in rows if r["case"] in names]
            totals = {}
            for rev in (False, True):
                timing = [r["medians"][stage] for r in group if r["reverse"] == rev]
                totals[rev] = {a: sum(t[a] for t in timing) for a in timing[0]}
            avg = {a: (totals[False][a] + totals[True][a]) / 2 for a in totals[False]}
            print(stage, *(f"{a}={t:.5f}" for a, t in avg.items()))
            for arm in avg:
                if arm == "w64_fused":
                    continue
                saved = [100 * (1 - t["w64_fused"] / t[arm]) for t in totals.values()]
                print(f"  vs {arm}: {avg[arm]-avg['w64_fused']:+.5f} ms",
                      f"{100*(1-avg['w64_fused']/avg[arm]):+.3f}% (orders {saved[0]:+.3f}%, {saved[1]:+.3f}%)")


def show_runs(root):
    found = False
    for marker in sorted(root.rglob("COMPLETE")):
        run = marker.parent
        info = json.loads((run / "manifest.json").read_text())
        opts = info["args"]
        if opts.get("profile") or (run / "traces/qsa-raw.csv").exists():
            continue
        found = True
        print(run, info["runtime"]["gpu"])
        if opts.get("phase") == "regroup":
            show_regroup(run)
        elif opts.get("phase") == "fusion":
            show_fusion(run / "fusion.jsonl")
        elif (run / "w64.jsonl").exists():
            model = opts.get("phase") == "w64"
            show_operator(run / "w64.jsonl", real=model, w64=True)
            if model:
                show_service(run, opts["rounds"], w64=True)
        elif opts.get("phase") == "teacher":
            from qsa_teacher_report import summarize
            summarize(run)
        elif opts.get("phase") in ("e2e", "e2e-v2"):
            show_service(run, opts["rounds"], v2=opts["phase"] == "e2e-v2")
        elif (run / "lazy.jsonl").exists():
            show_adaptive(run / "lazy.jsonl", real=opts.get("phase") == "lazy", lazy=True)
        elif (run / "adaptive.jsonl").exists():
            show_adaptive(run / "adaptive.jsonl", real=opts.get("phase") == "adaptive")
        elif (run / "operator.jsonl").exists():
            show_operator(run / "operator.jsonl", real=opts.get("phase") == "operator")
        elif (run / "v2.jsonl").exists():
            show_reload(run / "v2.jsonl", real=opts.get("phase") == "v2")
        elif (run / "reload.jsonl").exists():
            show_reload(run / "reload.jsonl", real=opts.get("phase") == "reload")
        elif (run / "hier.jsonl").exists():
            show_hier(run / "hier.jsonl", real=opts.get("phase") == "hier")
        elif (run / "indices.jsonl").exists():
            show_hybrid(run)
        elif (run / "union.jsonl").exists():
            show_union(run / "union.jsonl")
        elif (run / "columns.jsonl").exists():
            show_columns(run / "columns.jsonl")
        elif (run / "tail.jsonl").exists():
            show_tail(run / "tail.jsonl")
        elif (run / "qsa.jsonl").exists():
            print("Synthetic QSA, per-seed CUDA event medians (ms)")
            groups = defaultdict(list)
            for line in (run / "qsa.jsonl").read_text().splitlines():
                row = json.loads(line)
                groups[row["batch"], row["length"], tuple(row["config"])].append(row)
            for label, rows in groups.items():
                print(*label, " ".join(f"seed={r['seed']}: {r['median_ms']:.4f}" for r in rows),
                      f"max_rel_l2={max(r['rel_l2'] for r in rows):.3g}")
        elif (run / "micro.jsonl").exists():
            print(f"cp={opts['cp']} initial={opts['initial']} CUDA event medians (ms)")
            for line in (run / "micro.jsonl").read_text().splitlines():
                row = json.loads(line)
                fields = " ".join(f"{m}={ms:.4f}" for m, ms in row["median_ms"].items())
                print(row["case"], fields)
        else:
            print("state", opts["state"], "chunk", opts["chunk"], "concurrency", opts["concurrency"])
            groups = defaultdict(list)
            for line in (run / "serving.jsonl").read_text().splitlines():
                row = json.loads(line)
                groups[row["backend"], row["resolved"], row["length"]].append(row)
            for label, rows in sorted(groups.items()):
                metrics = " ".join(f"{k}={median(r[k] for r in rows):.2f}" for k in METRICS)
                print(*label, "rounds", len(rows), metrics)
    if not found:
        raise SystemExit("No completed, non-profile runs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    path = parser.parse_args().path
    if path.is_dir():
        show_runs(path)
    elif path.suffix == ".jsonl" and "fusion" in path.stem:
        show_fusion(path)
    elif path.suffix == ".sqlite":
        show_nsys(path)
    elif path.name == "lazy-sass.csv":
        show_lazy_sass(path)
    elif path.name in ("qsa-raw.csv", "union-raw.csv", "hier-raw.csv", "adaptive-raw.csv",
                       "reload-raw.csv", "v2-raw.csv", "operator-raw.csv", "lazy-raw.csv", "w64-raw.csv"):
        show_qsa_ncu(path)
    else:
        show_trace(path)
