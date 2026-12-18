"""Recompute the reported paired TTFT reductions using only the standard library."""
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median


def paired(path):
    groups = defaultdict(dict)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["gpu"], row["workload"], row["round"]
            arm, ms = row["variant"], float(row["ttft_ms"])
            if arm in groups[key] or not isfinite(ms) or ms <= 0:
                raise ValueError(f"Duplicate or invalid timing for {key}, {arm}")
            groups[key][arm] = ms
    for gpu, workload in sorted({k[:2] for k in groups}):
        arms = ("base", "v2", "w64") if gpu == "H100" else ("base", "packed", "g4_aligned", "v2")
        runs = [v for k, v in groups.items() if k[:2] == (gpu, workload)]
        if len(runs) != (12 if gpu == "H100" else 8) or any(set(r) != set(arms) for r in runs):
            raise ValueError(f"Incomplete comparison for {gpu}, {workload}")
        yield gpu, workload, arms, runs


def main():
    for gpu, case, arms, runs in paired(Path(__file__).with_name("ttft.csv")):
        print(f"{gpu} {case} ({len(runs)} rounds)")
        for arm in arms:
            ms = median(r[arm] for r in runs)
            print(f"  {arm:12s} {ms:7.3f} ms", end="")
            for base in ("base", arms[-2]):
                if arm == base or (base != "base" and arm != arms[-1]):
                    continue
                gains = [100 * (1 - r[arm] / r[base]) for r in runs]
                wins = sum(g > 0 for g in gains)
                print(f"   vs {base}: {median(gains):+.2f}% saved ({wins}/{len(runs)})", end="")
            print()


if __name__ == "__main__":
    main()
