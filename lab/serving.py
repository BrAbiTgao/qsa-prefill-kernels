"""One local-only SGLang server per run; no model download or SSH here."""
import argparse
from contextlib import contextmanager, suppress
import csv
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from sources import LOCK, new_run, sha256

METRICS = ("median_ttft_ms", "p95_ttft_ms", "p99_itl_ms", "input_throughput", "output_throughput")


def ncu_command(traces, launches, *, ordered=False, union=False, hier=False, operator=False, w64=False):
    sections = ("SpeedOfLight", "LaunchStats", "Occupancy", "SchedulerStats",
                "ComputeWorkloadAnalysis", "MemoryWorkloadAnalysis", "WarpStateStats")
    metrics = ("dram__bytes_read.sum", "dram__bytes_write.sum", "dram__bytes.sum.per_second",
               "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
               "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
               "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
               "smsp__warp_issue_stalled_wait_per_warp_active.pct")
    kernel = "_sparse_gqa_prefill"
    if ordered or union or hier:
        extra = "_mark|_pack|_attend" if union or hier else "_ordered_prefix"
        if hier:
            extra += "|_pack3|_hier_attend"
        if operator:
            extra += "|_finite|_guard_mark|_ordered_prefix"
        if w64:
            extra += "|_regroup|_pack_ordered"
        kernel = f"regex:^(_sparse_gqa_prefill|{extra})$"
        metrics += ("lts__t_sectors.sum", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
                    "smsp__inst_executed.sum")
    return [
        "ncu", "--target-processes", "all", "--profile-from-start", "off",
        "--kernel-name", kernel, "--launch-count", str(launches),
        "--cache-control", "none", "--clock-control", "none", "--replay-mode", "kernel",
        *(arg for section in sections for arg in ("--section", section)),
        "--metrics", ",".join(metrics), "--export", str(traces / "qsa"),
    ]


def collect_ncu(folder, launches, argv):
    # Keep NCU outside the server process group so it can finalize after shutdown.
    traces = folder / "traces"
    subprocess.run([*ncu_command(traces, launches), sys.executable, __file__, *argv],
                   env=dict(os.environ, QSA_NCU_RUN=str(folder)), check=True)
    report = traces / "qsa.ncu-rep"
    for page in ("raw", "details"):
        with (traces / f"qsa-{page}.csv").open("x") as f:
            subprocess.run(["ncu", "--import", str(report), "--page", page, "--csv",
                            "--print-units", "base"], stdout=f, check=True)
    with (traces / "qsa-raw.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["ID"]]
    if len(rows) != launches or any(r["Kernel Name"] != "_sparse_gqa_prefill" for r in rows):
        raise RuntimeError(f"Expected {launches} QSA launches; inspect qsa-raw.csv")
    (folder / "COMPLETE").touch()


def commands(a, length, target, traces=Path("traces")):
    endpoint = ["--host", "127.0.0.1", "--port", str(a.port)]
    server = [
        sys.executable, "-m", "sglang.launch_server", "--model-path", a.model, *endpoint,
        "--tp-size", "1", "--trust-remote-code", "--context-length", "32768",
        "--max-running-requests", "8", "--chunked-prefill-size", str(a.chunk),
        "--disable-radix-cache", "--no-ple-offload-embedding",
        "--mamba-ssm-dtype", a.state, "--linear-attn-decode-backend", "triton",
    ]
    if a.backend != "auto":
        server += ["--linear-attn-prefill-backend", a.backend]
    if a.mem_fraction_static is not None:
        server += ["--mem-fraction-static", str(a.mem_fraction_static)]
    client = [
        sys.executable, "-m", "sglang.benchmark.serving", *endpoint,
        "--backend", "sglang", "--dataset-name", "random-ids", "--tokenize-prompt",
        "--random-input-len", str(length), "--random-output-len", str(a.output),
        "--random-range-ratio", "1", "--max-concurrency", str(a.concurrency),
        "--num-prompts", str(a.requests), "--warmup-requests", "3",
        "--seed", str(a.seed), "--output-file", str(target),
    ]
    if a.profile:
        client.append("--profile")
    if a.nsys or a.ncu_qsa:
        client += ["--profile-activities", "CUDA_PROFILER"]
    if a.ncu_qsa:
        # Full-model kernel replay can page tens of GiB per profiled launch.
        server += ["--watchdog-timeout", "840"]
    if a.nsys:
        # Trace individual graph nodes only between the client's start/stop calls.
        server = [
            "nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
            "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop-shutdown", "--kill=none",
            "--output", str(traces / "server"), *server,
        ]
    return server, client


def resolved_backend(log, requested):
    names = set(re.findall(r"GDN kernel dispatcher: [^\n]*?extend=(\w+)", log))
    if len(names) != 1:
        raise RuntimeError(f"Missing or ambiguous GDN dispatcher log: {names}")
    actual = names.pop()
    if requested != "auto" and actual.lower() != requested + "gdnkernel":
        raise RuntimeError(f"Requested {requested}, got {actual}")
    return actual


@contextmanager
def serve(command, env, port, folder):
    with socket.socket() as test:
        test.bind(("127.0.0.1", port))
    log = folder / "server.log"
    with log.open("x") as f:
        proc = subprocess.Popen(command, env=env, stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            deadline = time.monotonic() + 900
            http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited early; inspect {log}")
                try:
                    with http.open(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                        if resp.status == 200:
                            break
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    pass
                time.sleep(2)
            else:
                raise TimeoutError(f"Server not ready within 900s: {log}")
            yield log.read_text(errors="replace")
        finally:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def validate(row, a, length):
    expected = {"completed": a.requests, "total_input_tokens": length * a.requests,
                "total_output_tokens": a.output * a.requests}
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"{key}: expected {value}, got {row.get(key)}")
    data = {key: row[key] for key in METRICS}
    if any(not math.isfinite(x) or x <= 0 for x in data.values()):
        raise ValueError("Missing or invalid streaming metrics")
    return data | expected


def run(a):
    model = Path(a.model)
    if sha256(model / "config.json") != LOCK["model"]["config_sha256"]:
        raise SystemExit("Wrong model config; use the pinned Qwen4 FP8 snapshot")
    if a.ncu_qsa and "QSA_NCU_RUN" not in os.environ:
        folder = new_run("ncu-qsa-" + a.backend, vars(a))
        (folder / "traces").mkdir()
        return collect_ncu(folder, a.ncu_launches, sys.argv[1:])
    folder = (Path(os.environ["QSA_NCU_RUN"]) if a.ncu_qsa else
              new_run(("profile-" if a.profile else "serve-") + a.backend, vars(a)))
    print("Server log:", folder / "server.log", flush=True)
    traces = folder / "traces"
    traces.mkdir(exist_ok=a.ncu_qsa)
    env = dict(os.environ, SGLANG_ADMIN_API_KEY=secrets.token_hex(32),
               SGLANG_TORCH_PROFILER_DIR=str(traces), HF_HUB_OFFLINE="1",
               NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1")
    server, _ = commands(a, a.lengths[0], "unused", traces)
    # Raw benchmark JSON can include server config. Keep only validated public metrics.
    with serve(server, env, a.port, folder) as log, tempfile.TemporaryDirectory() as tmp:
        actual = resolved_backend(log, a.backend)
        print("GDN extend:", actual, flush=True)
        filename = "profile-check.jsonl" if a.profile else "serving.jsonl"
        with (folder / filename).open("x") as f:
            for rep in range(a.rounds):
                for length in (a.lengths if rep % 2 == 0 else reversed(a.lengths)):
                    label = f"r{rep}-l{length}"
                    target = Path(tmp) / f"{label}.jsonl"
                    _, client = commands(a, length, target)
                    with (folder / f"{label}.log").open("x") as stream:
                        subprocess.run(client, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                       check=True, timeout=900)
                    row = validate(json.loads(target.read_text()), a, length)
                    row.update(length=length, round=rep, backend=a.backend, resolved=actual)
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                    print(label, row, flush=True)
        if a.ncu_qsa:
            events = (folder / f"{label}.log").read_text(errors="replace")
            if not all(s in events for s in ("Profiler started", "Profiler stopped")):
                raise RuntimeError("CUDA Profiler API window not confirmed")
            return
        if a.profile:
            pattern = "server.nsys-rep" if a.nsys else "*.json*"
            for _ in range(60):
                if any(p.stat().st_size for p in traces.rglob(pattern) if p.is_file()):
                    break
                time.sleep(1)
            else:
                raise RuntimeError("No profile produced; inspect client log and admin access")
    if a.nsys:
        subprocess.run(["nsys", "export", "--type=sqlite", "--output", str(traces / "server.sqlite"),
                        str(traces / "server.nsys-rep")], check=True, timeout=180)
    (folder / "COMPLETE").touch()


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("MODEL_PATH", ""))
    parser.add_argument("--backend", choices=("auto", "triton", "flashinfer"), default="auto")
    parser.add_argument("--state", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--port", default=30000, type=int)
    parser.add_argument("--chunk", default=16384, type=int)
    parser.add_argument("--mem-fraction-static", type=float,
                        help="GPU fraction for weights and KV cache (default: SGLang auto)")
    parser.add_argument("--lengths", nargs="+", type=int, default=[4096, 16384])
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--requests", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--output", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", action="store_true")
    profiler = parser.add_mutually_exclusive_group()
    profiler.add_argument("--nsys", action="store_true", help="Profile one case with Nsight Systems instead of Kineto")
    profiler.add_argument("--ncu-qsa", action="store_true", help="Profile Qwen4 sparse prefill launches with NCU")
    parser.add_argument("--ncu-launches", type=int, default=2, choices=range(1, 11))
    parser.add_argument("--run", action="store_true", help="Start server using trusted local model code")
    a = parser.parse_args(argv)
    if a.nsys or a.ncu_qsa:
        a.profile = True
    if a.run and not a.model:
        parser.error("Set MODEL_PATH to a trusted local snapshot, or pass --model")
    if not a.model:
        a.model = "/path/to/Qwen4-35B-A3B-FP8"
    if a.mem_fraction_static is not None and not 0 < a.mem_fraction_static < 1:
        parser.error("--mem-fraction-static must be between 0 and 1 (exclusive)")
    if not (1 <= a.concurrency <= min(8, a.requests) and a.rounds > 0 and a.output >= 2):
        parser.error("Need 1..8 concurrency <= requests, >=1 round and >=2 output tokens")
    if (min(a.lengths) <= 0 or max(a.lengths) + a.output > 32768
            or len(set(a.lengths)) != len(a.lengths) or not 0 < a.chunk <= 32768):
        parser.error("Use unique lengths fitting context 32768 and a positive chunk <= 32768")
    if a.profile and (a.rounds != 1 or len(a.lengths) != 1):
        parser.error("Capture a single profile case per run")
    return a


if __name__ == "__main__":
    args = parse()
    if args.run:
        run(args)
    else:
        print("Plan only. Use --run on the rented GPU.")
        if args.ncu_qsa:
            print(shlex.join(ncu_command(Path("traces"), args.ncu_launches)))
        print(shlex.join(commands(args, args.lengths[0], "unused")[0]))
        for size in args.lengths:
            print(shlex.join(commands(args, size, f"l{size}.jsonl")[1]))
