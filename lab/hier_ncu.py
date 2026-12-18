"""Offline H200 G4/S16 instruction and PC diagnostics. See notes 36 and 38."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
import re
from statistics import median
import subprocess

from report import hier_labels, reload_labels, v2_labels


@dataclass
class Instruction:
    pc: int
    op: str
    text: str
    count: int
    samples: dict


def source_csv(stream):
    launches = []
    for row in csv.reader(stream):
        if not row:
            continue
        if row[0] == "Kernel Name":
            code = []
            launches.append((row[1], code))
            header = None
        elif row[0] == "Address":
            header = row
        elif row[0].startswith("0x"):
            if not launches or not header:
                raise ValueError("SASS without a kernel or column header")
            fields = dict(zip(header, row))
            inst = re.sub(r"^@!?\w+\s+", "", fields["Source"].strip())
            samples = {k: int(v.replace(",", "")) for k, v in fields.items()
                       if k.endswith(" (Not Issued)")}
            code.append(Instruction(int(row[0], 16), inst.split()[0].split(".")[0], inst,
                                    int(fields["Instructions Executed"].replace(",", "")), samples))
    return launches


def hot_loops(code):
    # These SM90 kernels have one or two flat loops. Exclude the dead final BRA.
    index = {ins.pc: j for j, ins in enumerate(code)}
    loops = []
    for j, ins in enumerate(code):
        if ins.op != "BRA" or not ins.count:
            continue
        start = int(ins.text.split()[-1], 16)
        if start >= ins.pc:
            continue
        loop = code[index[start]:j + 1]
        if any(x.op == "HMMA" for x in loop):
            if any(x.count != ins.count for x in loop) or (loops and loops[-1][-1].pc >= start):
                raise ValueError("Not a flat, constant-work attention loop")
            loops.append(loop)
    return loops


def first_uses(loop):
    """Syntactic base-register distances, not a full register dependency graph."""
    pending, matches = {}, []
    for j, ins in enumerate(loop):
        regs = re.findall(r"\bR(?:\d+|Z)\b", ins.text)
        if ins.op == "HMMA":
            for reg in regs[1:3]:
                if reg in pending:
                    matches.append((j - pending.pop(reg) - 1, j))
        if regs and regs[0] in pending:
            raise ValueError(f"Ambiguous LDSM lifetime near {ins.pc:#x}")
        if ins.op == "LDSM":
            pending[regs[0]] = j
    if pending or not matches:
        raise ValueError("Missing direct LDSM to HMMA uses")
    return matches


def gap_samples(matches, hmma, counts):
    """Count each HMMA PC once, even if both of its inputs are new LDSM results."""
    gaps = {}
    for gap, j in matches:
        gaps[j] = min(gap, gaps.get(j, gap))
    buckets = Counter()
    for j in hmma:
        if j not in gaps:
            buckets["other"] += counts[j]
        else:
            gap = gaps[j]
            key = "0-1" if gap <= 1 else "2-3" if gap <= 3 else "4+"
            buckets[key] += counts[j]
    return buckets


def loop_report(label, code, loop):
    n = loop[0].count
    hist = Counter(x.op for x in loop)
    print(label, f"{loop[0].pc-code[0].pc:#x}..{loop[-1].pc-code[0].pc:#x}",
          "warp rounds", n, "inst/round", len(loop),
          {op: hist[op] for op in ("HMMA", "LDSM", "LDGSTS", "FMUL", "NOP", "LDL", "STL")})
    hmma = [j for j, ins in enumerate(loop) if ins.op == "HMMA"]
    if len(hmma) not in (64, 128):
        raise ValueError("Unexpected HMMA count; check the SM90 layout")
    matches = first_uses(loop)
    near = {j for gap, j in matches if gap <= 1}
    boundary = hmma[len(hmma) // 2 - 1]
    print("  LDSM to first named HMMA: median gaps QK/PV",
          *(median(g for g, j in matches if (j <= boundary) == qk) for qk in (True, False)),
          "loads <=1 apart", sum(g <= 1 for g, _ in matches), "/", len(matches),
          "gap<=3", sum(g <= 3 for g, _ in matches), "gap<=7", sum(g <= 7 for g, _ in matches))
    if not loop[0].samples:
        return
    total = sum(sum(ins.samples.values()) for ins in loop)
    if not total:
        raise ValueError("No not-issued PC samples in this loop")
    for kind in ("long_sb", "short_sb", "wait"):
        key = f"stall_{kind} (Not Issued)"
        counts = [ins.samples[key] for ins in loop]
        peak = loop[counts.index(max(counts))]
        print(f"  {kind}: {sum(counts)}/{total} not-issued; {1000*sum(counts)/n:.2f}/1k rounds;",
              f"top +{peak.pc-code[0].pc:#x} {peak.text} ({max(counts)})")
        if kind == "short_sb":
            qk = sum(counts[j] for j in hmma if j <= boundary)
            pv = sum(counts[j] for j in hmma if j > boundary)
            print("  short at near HMMA / all HMMA:", sum(counts[j] for j in near), "/",
                  qk + pv, f"({len(near)}/{len(hmma)} PCs)")
            print(f"  HMMA short not-issued/1k rounds: QK={1000*qk/n:.2f}",
                  f"PV={1000*pv/n:.2f} total={1000*(qk+pv)/n:.2f}")
            for part, pcs in (("QK", hmma[:len(hmma)//2]), ("PV", hmma[len(hmma)//2:])):
                by_gap = gap_samples(matches, pcs, counts)
                print(f"    {part} by gap/1k:", " ".join(
                    f"{key}={1000*by_gap[key]/n:.2f}" for key in ("0-1", "2-3", "4+", "other")))


def compare(traces):
    labelers = {"v2": v2_labels, "reload": reload_labels, "hier": hier_labels}
    found = [k for k in labelers if (traces / f"{k}-raw.csv").exists()]
    if len(found) != 1:
        raise ValueError("Expected one hier, reload or v2 raw report")
    kind = found[0]
    labeler = labelers[kind]
    with (traces / f"{kind}-raw.csv").open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["ID"]]
    labels = labeler([r["Kernel Name"] for r in rows])
    source = traces / f"{kind}-sass.csv"
    if source.is_file():
        with source.open(newline="") as stream:
            launches = source_csv(stream)
    else:
        data = subprocess.check_output(["ncu", "--import", str(traces / "qsa.ncu-rep"), "--page",
                                        "source", "--print-source", "sass", "--csv", "--print-units",
                                        "base"], text=True)
        launches = source_csv(StringIO(data))
    if labeler([name for name, _ in launches]) != labels:
        raise ValueError("SASS and raw launch order differ")
    rounds = None
    for idx, label in enumerate(labels):
        if kind == "hier" and label not in ("g4:_attend", "s16:_hier_attend"):
            continue
        code = launches[idx][1]
        loops = hot_loops(code)
        phases = ["G4"] if label.endswith(":_attend") else ["middle"]
        if len(loops) == 2 and label.split(":")[0] in ("s16", "reload", "aligned_only", "aligned", "v1", "v2"):
            phases.append("private")
        n = sum(loop[0].count for loop in loops)
        if not n or (rounds is not None and n != rounds):
            raise ValueError("G4 and S16 must have equal nonzero KV rounds")
        rounds = n
        row = rows[idx]
        inst = sum(ins.count for ins in code)
        if inst != int(row["smsp__inst_executed.sum"].replace(",", "")):
            raise ValueError("Dynamic SASS count disagrees with raw counters")
        cycles = float(row["sm__cycles_active.sum"].replace(",", ""))
        # Mean active cycles per SM times the sum of resident warps across SMs.
        warp_sum = float(row["sm__warps_active.sum.per_cycle_active"].replace(",", ""))
        warp_cycles = float(row["sm__cycles_active.avg"].replace(",", "")) * warp_sum / n
        outside = inst - sum(len(loop) * loop[0].count for loop in loops)
        print(label, "instructions", inst, "outside loops", outside)
        print(f"  per warp round: {inst/n:.2f} inst, {cycles/n:.2f} SM cycles, ~{warp_cycles:.1f} warp cycles")
        for reason in ("long_scoreboard", "short_scoreboard", "wait"):
            pct = float(row[f"smsp__warp_issue_stalled_{reason}_per_warp_active.pct"])
            print(f"  {reason} ~{warp_cycles*pct/100:.1f} warp cycles/round")
        for name, loop in zip(phases, loops, strict=True):
            loop_report(name, code, loop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, help="profile-hier, profile-reload or profile-v2 traces directory")
    parser.add_argument("--s16-samples", type=Path, help="Separate SourceCounters CSV, first launch S16")
    args = parser.parse_args()
    compare(args.traces)
    if args.s16_samples:
        with args.s16_samples.open(newline="") as stream:
            launches = source_csv(stream)
        if not launches or launches[0][0] != "_hier_attend" or not launches[0][1]:
            raise ValueError("Missing S16 launch")
        code = launches[0][1]
        if not code[0].samples:
            raise ValueError("Expected S16 with SourceCounters in the first launch")
        print("Separate S16 sample capture (not paired with the G4 above):")
        for phase, loop in zip(("middle", "private"), hot_loops(code), strict=True):
            loop_report(phase, code, loop)


if __name__ == "__main__":
    main()
