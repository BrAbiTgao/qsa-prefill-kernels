"""CPU replay of PageWeaver Algorithm 1 on the QSA tail, retaining V2's G4/2+2.

Inputs are single-request lab captures. Only indices and cu are opened. Archived
tile counts can reproduce the baseline, but cannot drive the greedy search.
"""
import argparse
import json
from pathlib import Path

from qsa_hybrid import PREFIX, check_tail


def load_masks(path):
    import torch
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as data:
        cu = data.get_tensor("cu")
        indices = data.get_tensor("indices")
    n = len(indices)
    if (cu.tolist() != [0, n] or indices.dtype != torch.int32
            or n not in (4096, 16384)):
        raise ValueError("Expected one fresh 4K or 16K QSA capture")
    return row_masks(indices)


def row_masks(indices):
    import numpy as np

    n = len(indices)
    check_tail(indices, n)
    # The first residual token belongs to a real block even when only one
    # token is visible. Match qsa_union._mark; padding is not a selected block.
    blocks = indices[PREFIX:, ::4].numpy() // 4
    masks = []
    for start in range(0, len(blocks), 1024):
        rows = blocks[start:start + 1024]
        bits = np.zeros((len(rows), n // 4), dtype=np.uint8)
        r, c = np.nonzero(rows >= 0)
        bits[r, rows[r, c]] = 1
        masks.extend(int.from_bytes(row, "little")
                     for row in np.packbits(bits, axis=1, bitorder="little"))
    return masks


def regroup(masks, window, group):
    """Each request-local window starts in position order, also the tie-break."""
    if group not in (4, 8) or window < group or window % group:
        raise ValueError("Window must be a positive multiple of group size")
    order = []
    for lo in range(0, len(masks), window):
        remaining = list(range(lo, min(lo + window, len(masks))))
        while remaining:
            seed = remaining.pop(0)
            order.append(seed)
            union = masks[seed]
            for _ in range(min(group - 1, len(remaining))):
                missing = ~union
                row = min(remaining, key=lambda i: (masks[i] & missing).bit_count())
                remaining.remove(row)
                union |= masks[row]
                order.append(row)
    return order


def layout(masks, order):
    """Return G4 widths, V2 private-pair counts, and hypothetical G8 widths."""
    if len(masks) % 8 or sorted(order) != list(range(len(masks))):
        raise ValueError("Expected a permutation of complete 8-row tiles")
    unions, pairs = [], []
    for i in range(0, len(order), 4):
        a, b, c, d = (masks[j] for j in order[i:i + 4])
        left, right = a | b, c | d
        unions.append(left | right)
        pairs.append(min((left & ~right).bit_count(), (right & ~left).bit_count()))
    widths8 = [(a | b).bit_count() for a, b in zip(unions[::2], unions[1::2])]
    return [u.bit_count() for u in unions], pairs, widths8


def counts(widths, pairs, widths8=None):
    """Nonpadding K/V token visits per KV head; QK or PV cells per Q head."""
    if not widths or len(widths) != len(pairs) or any(
            u <= 0 or not 0 <= 2 * p <= u for u, p in zip(widths, pairs)):
        raise ValueError("Invalid V2 tile counts")
    rounds = sum((u + 7) // 8 for u in widths)
    private = sum(p // 4 for p in pairs)
    cells = 128 * rounds - 64 * private
    # A permutation does not change the total of the original 1,2,3,0 tails.
    useful = len(widths) * (4 * PREFIX + 6)
    if cells < useful:
        raise ValueError("Computed work cannot be less than valid work")
    result = dict(kv_tokens=4 * sum(widths), kv_slots=32 * rounds,
                  private_rounds=private, cells=cells, valid=useful,
                  invalid=cells - useful)
    if widths8 is not None:
        if len(widths8) * 2 != len(widths) or any(
                not max(a, b) <= u <= a + b
                for a, b, u in zip(widths[::2], widths[1::2], widths8)):
            raise ValueError("Inconsistent G8 and G4 union widths")
        # Separate counterfactual: perfect transfer sharing across two G4 CTAs.
        # This is NOT the memory cost of V2 with a different permutation.
        result["ideal_g8_kv_tokens"] = 4 * sum(widths8)
    return result


def archived(path):
    """Read only pre-aggregated real lab data. Never infer missing block IDs."""
    with path.open() as f:
        records = [json.loads(line) for line in f]
    by_case = {}
    for record in records:
        if record["n"] != 16384 or record["layer"] != 39:
            continue
        case = f"case{record['case']}-layer39"
        by_case.setdefault(case, {})[record.get("rows", 4)] = record
    if not by_case:
        raise ValueError("No 16K layer 39 captures in archive")
    for name, groups in by_case.items():
        four = groups[4]
        widths = four["blocks"]
        if len(widths) != (16384 - PREFIX) // 4:
            raise ValueError("Incomplete G4 archive")
        if "pairs" in four:
            pairs = four["pairs"]
            stats = counts(widths, pairs)
            work = four["work"]["16"]
            if (stats["kv_slots"] != 32 * work["g4_steps"]
                    or stats["private_rounds"] != work["private_steps"]):
                raise ValueError("Mismatch with archived V2 schedule")
            yield name, (widths, pairs, None)
        else:
            halves = groups[2]["blocks"]
            # min(|L-R|, |R-L|) = |L union R| - max(|L|, |R|).
            pairs = [u - max(a, b) for u, a, b in
                     zip(widths, halves[::2], halves[1::2], strict=True)]
            yield name, (widths, pairs, groups[8]["blocks"])


def diagnostics(masks):
    # Exclude the partial block only for the overlap statistic. Use all
    # sliding pairs at each distance, not just the even/odd pairs of note 05.
    full = [mask if i % 4 == 3 else mask & ~(1 << ((PREFIX + i) // 4))
            for i, mask in enumerate(masks)]
    if not all(row.bit_count() == 512 for row in full):
        raise ValueError("Expected 512 complete blocks per tail query")
    overlaps = {}
    for lag in range(1, 129):
        shared = sum((a & b).bit_count() for a, b in zip(full, full[lag:]))
        overlaps[lag] = round(100 * shared / ((len(full) - lag) * 512), 4)

    # Fixed G4 oracle: changing its two pairs can only change private rounds.
    better = extra = 0
    for i in range(0, len(masks), 4):
        a, b, c, d = masks[i:i + 4]
        width = (a | b | c | d).bit_count()
        rounds = [(width - max(left.bit_count(), right.bit_count())) // 4
                  for left, right in ((a | b, c | d), (a | c, b | d), (a | d, b | c))]
        gain = max(rounds) - rounds[0]
        better += gain > 0
        extra += gain
    return dict(overlap_pct_by_lag=overlaps, better_pair_tiles=better,
                best_pair_cells_saved=64 * extra)


def simulate(masks, windows, reference=None):
    base = layout(masks, range(len(masks)))
    if reference is not None and any(
            expected is not None and expected != actual
            for expected, actual in zip(reference, base, strict=True)):
        raise ValueError("Capture and archived tile counts differ; check run ID")
    original = counts(*base)
    yield "V2", original
    for window in windows:
        for group in (8, 4):
            # G8 searches as in the paper, then feeds two consecutive G4 CTAs.
            # G4 resets the greedy union at V2's actual CTA boundary instead.
            order = regroup(masks, window, group)
            result = counts(*layout(masks, order))
            for key in ("kv_tokens", "kv_slots", "cells", "invalid"):
                result[key + "_saved_pct"] = round(
                    100 * (1 - result[key] / original[key]), 4) if original[key] else None
            yield f"W{window}-G{group}-V2", result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="*")
    parser.add_argument("--archive", type=Path, help="matching hier.jsonl or union.jsonl")
    parser.add_argument("--windows", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--diagnostics", action="store_true",
                        help="Include lag overlap and the fixed-G4 pairing oracle")
    args = parser.parse_args()
    refs = dict(archived(args.archive)) if args.archive else {}
    if not args.captures:
        if not refs:
            parser.error("Supply .safetensors captures or an archive for baseline only")
        for case, ref in refs.items():
            print(json.dumps(dict(case=case, mode="V2-archive-only", **counts(*ref))))
        return

    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for path in args.captures:
        masks = load_masks(path)
        ref = refs[path.stem] if refs else None
        for mode, stats in simulate(masks, args.windows, ref):
            if mode == "V2" and args.diagnostics:
                stats.update(diagnostics(masks))
            print(json.dumps(dict(case=path.stem, run=path.parent.parent.name,
                                  mode=mode, **stats)), flush=True)


if __name__ == "__main__":
    main()
