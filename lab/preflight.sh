#!/usr/bin/env bash
# Run inside the rented GPU environment, before downloading any weights.
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d "${TMPDIR:-/tmp}/qwen4-check.XXXXXX")
echo "Profiler smoke reports: $out"
nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv
df -h . "$HOME"
if [[ -d ${HF_HOME:-} ]]; then
    df -h "$HF_HOME"
fi
python3 - <<'PY'
from importlib.metadata import version, PackageNotFoundError
import torch
for name in ("torch", "sglang", "flashinfer-python", "tilelang", "triton", "flash-qla", "transformers"):
    try:
        print(name, version(name))
    except PackageNotFoundError:
        print(name, "not installed")
print("Torch CUDA", torch.version.cuda)
assert torch.cuda.device_count() == 1, "Select ONE device with CUDA_VISIBLE_DEVICES"
p = torch.cuda.get_device_properties(0)
print(p.name, "SM count", p.multi_processor_count)
assert (p.major, p.minor) == (9, 0), "This experiment targets Hopper SM90"
PY
ncu --version
nsys --version
smoke='import torch; x=torch.ones(2**20,device="cuda"); x.add_(1); torch.cuda.synchronize()'
ncu --csv --print-units base --metrics dram__bytes_read.sum --launch-count 2 \
    python3 -c "$smoke" | tee "$out/counters.csv"
python3 - "$out/counters.csv" <<'PY'
import csv
import sys

with open(sys.argv[1], newline="") as f:
    rows = csv.DictReader(line for line in f if not line.startswith("==") and line.strip())
    values = [row["Metric Value"].replace(",", "") for row in rows
              if row.get("Metric Name") == "dram__bytes_read.sum"]
if not values or not all(value.isdigit() for value in values):
    raise SystemExit("No numeric DRAM counters; stop before downloading weights")
print("NCU read bytes:", values)
PY
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o "$out/smoke" python3 -c "$smoke"
nsys stats --report cuda_gpu_kern_sum "$out/smoke.nsys-rep"
echo "Check the numeric DRAM counters and kernel table before continuing."
