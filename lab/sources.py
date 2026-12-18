"""Check source pins locally. Network and weight downloads are opt-in."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT / "sources.json").read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_snapshot(path):
    """Validate the offline cache without materializing any tensors or using a GPU."""
    from safetensors import safe_open

    if sha256(path / "config.json") != LOCK["model"]["config_sha256"]:
        raise ValueError("Unexpected model config")
    index = json.loads((path / "model.safetensors.index.json").read_text())
    shards = {}
    for key, name in index["weight_map"].items():
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Invalid shard name: {name}")
        shards.setdefault(name, set()).add(key)
    if not shards:
        raise ValueError("Empty snapshot index")
    for name, expected in shards.items():
        with safe_open(str(path / name), framework="pt", device="cpu") as f:
            if not expected.issubset(f.keys()):
                raise ValueError(f"Missing weights in {name}")
    print(f"Config and headers OK: {len(shards)} shards, {len(index['weight_map'])} tensors. No payload hash check.")


def runtime():
    import torch

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("Select exactly one SM90 GPU with CUDA_VISIBLE_DEVICES")
    props = torch.cuda.get_device_properties(0)
    packages = {}
    for name in ("sglang", "flashinfer-python", "torch", "flash-qla", "tilelang", "triton", "transformers"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    hashes = {}
    for rel, pin in LOCK["runtime_files"].items():
        package, subpath = rel.split("/", 1)
        spec = util.find_spec(package)
        if spec and spec.origin:
            path = Path(spec.origin).parent / subpath
            hashes[rel] = sha256(path) if path.is_file() else None
            if hashes[rel] != pin:
                print(f"WARNING: {rel} differs from the reference source")
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()[0]
    return dict(gpu=props.name, sms=props.multi_processor_count, cuda=torch.version.cuda,
                driver=driver, uuid=str(getattr(props, "uuid", "unknown")),
                packages=packages, hashes=hashes)


def new_run(label, params):
    path = ROOT / "results" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ-") + label)
    path.mkdir(parents=True, mode=0o700)
    info = dict(args=params, runtime=runtime(), lock=LOCK,
                scripts={p.name: sha256(p) for p in ROOT.glob("*.py")})
    (path / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Run:", path, flush=True)
    return path


def git(path, *args):
    return subprocess.check_output(["git", "-C", path, *args], text=True).strip()


def verify(name, fetch):
    repo, revision = LOCK["repos"][name]
    path = ROOT / "upstream" / name
    if fetch and not path.exists():
        path.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            tree = Path(tmp) / name
            git(tmp, "init", "-q", name)
            git(tree, "remote", "add", "origin", f"https://github.com/{repo}.git")
            git(tree, "fetch", "--depth=1", "--no-tags", "origin", revision)
            git(tree, "switch", "-q", "--detach", revision)
            tree.rename(path)
    if not (path / ".git").is_dir():
        raise SystemExit(f"Missing {name}: run python3 sources.py fetch {name}")
    head = git(path, "rev-parse", "HEAD")
    dirty = git(path, "status", "--porcelain", "--untracked-files=no")
    if head != revision or dirty:
        raise SystemExit(f"{name} differs from pin: HEAD={head}, tracked changes={bool(dirty)}")
    print(name, head)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "fetch", "download-model", "check-model"))
    parser.add_argument("names", nargs="*", help="Repository names; defaults to all four")
    args = parser.parse_args()
    if args.action == "check-model":
        if len(args.names) != 1:
            parser.error("check-model requires the snapshot directory")
        check_snapshot(Path(args.names[0]))
        return
    if args.action == "download-model":
        if args.names:
            parser.error("download-model takes no repository names")
        from huggingface_hub import snapshot_download
        model = LOCK["model"]
        print(snapshot_download(repo_id=model["id"], revision=model["revision"]))
        return
    for name in args.names or LOCK["repos"]:
        if name not in LOCK["repos"]:
            parser.error(f"unknown repository {name}")
        verify(name, args.action == "fetch")


if __name__ == "__main__":
    main()
