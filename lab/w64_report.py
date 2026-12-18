"""Join a W64 service run and both all-layer NCU runs. No GPU or private data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

from qsa_adaptive import LAYERS
from qsa_hybrid import W64_ARMS
from report import read_qsa_ncu, sass_counts, show_operator, show_service


def read(run, name):
    return [json.loads(line) for line in (run / f"{name}.jsonl").read_text().splitlines()]


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def timing_rows(data):
    for (case, layer), row in sorted(data.items()):
        ms = row["medians"]
        result = dict(case=case, layer=layer, search_us=ms["search"]["w64"] * 1000)
        for stage in ("attention", "operator"):
            for arm in W64_ARMS:
                result[f"{stage}_{arm}_ms"] = ms[stage][arm]
            for arm in ("base", "v2"):
                result[f"{stage}_saved_vs_{arm}_pct"] = 100 * (1 - ms[stage]["w64"] / ms[stage][arm])
        for arm in ("v2", "w64"):
            check = row["checks"][arm]
            result.update({f"{arm}_{k}": v for k, v in check["work"].items()})
            result[f"{arm}_rel_l2"] = check["vs_row"]["rel_l2"]
        yield result


def ttft_rows(run, rounds):
    bench = {(r["round"], r["variant"]): r["median_ttft_ms"] for r in read(run, "ab")}
    prompt = {(r["case"], r["round"], r["variant"]): r["ttft_ms"] for r in read(run, "prompt_ttft")}
    for case in ("random-ids", 2, 3):
        samples = []
        for i in range(rounds):
            ms = {a: bench[i, a] if case == "random-ids" else prompt[case, i, a] for a in W64_ARMS}
            row = dict(case=case, round=i, **{a + "_ms": t for a, t in ms.items()})
            for a in ("base", "v2"):
                row[f"saved_vs_{a}_ms"] = ms[a] - ms["w64"]
                row[f"saved_vs_{a}_pct"] = 100 * (1 - ms["w64"] / ms[a])
            samples.append(row)
            yield row
        for a in ("base", "v2"):
            gains = [row[f"saved_vs_{a}_pct"] for row in samples]
            delta = median(row[f"saved_vs_{a}_ms"] for row in samples)
            print(case, "TTFT W64 vs", a, f"{delta:+.3f} ms saved, {median(gains):+.2f}%",
                  f"wins={sum(g > 0 for g in gains)}/{rounds}")


def counter_rows(traces, case, data):
    raw = list(read_qsa_ncu(traces / "w64-raw.csv", expected_launches=len(LAYERS) * 19))
    names = [shape[0].split(":")[1] for shape, _ in raw]
    counts = sass_counts(traces / "w64-sass.csv", names)
    for j, (((label, grid, block), fields), ops) in enumerate(zip(raw, counts, strict=True)):
        layer = LAYERS[j // 19]
        path, kernel = label.split(":")
        stage, arm, *_ = path.split("/")
        if kernel == "_hier_attend":
            # SM90: across both KV heads, each 128/64-cell round issues
            # 4x as many dynamic HMMA warp instructions as cells per Q head.
            cells = data[case, layer]["checks"][arm]["work"]["cells"]
            if ops["HMMA"] != cells * 4:
                raise ValueError(f"HMMA mismatch {case} {layer} {arm}: {ops['HMMA']} vs {cells * 4}")
        yield dict(case=case, layer=layer, launch=j, stage=stage, variant=arm, kernel=kernel,
                   grid=grid, block=block, **ops, **fields)


def check_export(profile):
    if (profile / "COMPLETE").exists():
        return
    # A full .ncu-rep can be exported locally even if the remote CSV job was interrupted.
    local = json.loads((profile / "LOCAL_EXPORT.json").read_text())
    for name in ("qsa.ncu-rep", "w64-raw.csv", "w64-sass.csv"):
        digest = hashlib.sha256()
        with (profile / "traces" / name).open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != local["sha256"][name]:
            raise ValueError(f"Changed local NCU export: {name}")


def summarize(run, profiles):
    manifest = json.loads((run / "manifest.json").read_text())
    rounds = manifest["args"]["rounds"]
    if not (run / "COMPLETE").exists() or manifest["args"]["phase"] != "w64":
        raise ValueError("Expected a completed W64 model run")
    show_operator(run / "w64.jsonl", real=True, w64=True)
    show_service(run, rounds, w64=True)
    data = {(r["case"], r["layer"]): r for r in read(run, "w64")}
    write(run / "w64-layers.csv", list(timing_rows(data)))
    write(run / "w64-ttft.csv", list(ttft_rows(run, rounds)))
    if not profiles:
        return
    captures = {}
    for profile in profiles:
        check_export(profile)
        info = json.loads((profile / "manifest.json").read_text())
        opts = info["args"]
        replay = Path(opts["replay"])
        if (not opts["ncu"] or not opts["w64"]
                or not opts["all_layers"] or replay.parent.parent.name != run.name
                or info["runtime"]["uuid"] != manifest["runtime"]["uuid"]
                or info["scripts"] != manifest["scripts"]):
            raise ValueError(f"Mismatched model run or incomplete NCU run: {profile}")
        case = {"case2-layer39": 2, "case3-layer39": 3}[replay.stem]
        captures[case] = profile / "traces"
    if len(profiles) != 2 or set(captures) != {2, 3}:
        raise ValueError("Need both NCU runs")
    rows = [row for case in (2, 3) for row in counter_rows(captures[case], case, data)]
    write(run / "w64-counters.csv", rows)
    print("Validated launches:", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("profiles", nargs="*", type=Path)
    args = parser.parse_args()
    summarize(args.model, args.profiles)
