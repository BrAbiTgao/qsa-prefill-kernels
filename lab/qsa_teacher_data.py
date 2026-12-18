"""Prepare public pilot documents. Only --build downloads text, never weights."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen

from sources import LOCK, ROOT, sha256

LENGTHS = (4096, 16384)
STEPS = 64
CORPUS = ROOT / "teacher_corpus.jsonl.gz"
INDEX = ROOT / "teacher_corpus.lock.json"
# Keep one separate Chinese and one English document for the sampler smoke test.
BOOKS = {"zh": (24264, 23962, 23863, 23910, 24032, 23818, 25349, 23835, 25124, 25376, 24138, 24099),
         "en": (1342, 2701, 84, 1661, 98, 2600, 1260, 76, 1400, 4300, 174, 345)}
CODE = ("managers/scheduler", "mem_cache/memory_pool", "layers/attention/aiter_backend",
        "models/deepseek_v4", "mem_cache/unified_radix_cache", "models/kimi_k3",
        "managers/tokenizer_manager", "disaggregation/decode", "model_executor/model_runner",
        "speculative/dflash_worker_v2")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def book(number, lang):
    cache = ROOT / "results" / "teacher-books"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{number}.txt"
    if not path.exists():
        url = f"https://gutenberg.pglaf.org/cache/epub/{number}/pg{number}.txt"
        time.sleep(1)
        with urlopen(url, timeout=45) as response:
            raw = response.read(260000)
        if len(raw) < 120000:
            raise ValueError(f"Short or invalid book: {number}")
        path.write_bytes(raw)
    lines = path.read_bytes().decode("utf-8-sig", errors="ignore").splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("*** START OF")), None)
    if start is None:
        raise ValueError(f"No book boundary: {number}")
    body = "\n".join(lines[start + 1:])
    offset, chars = (6000, 35000) if lang == "zh" else (30000, 120000)
    text = body[offset:offset + chars]
    if len(text) < chars or "*** END OF" in text:
        raise ValueError(f"Insufficient book body: {number}")
    return text


def build():
    docs = []
    for lang, ids in BOOKS.items():
        for i, number in enumerate(ids):
            print("Preparing", lang, number, flush=True)
            docs.append(dict(doc_id=f"pg-{number}", split="pilot" if i else "smoke", domain=lang,
                             source=f"https://www.gutenberg.org/ebooks/{number}", text=book(number, lang)))
    rev = LOCK["repos"]["sglang"][1]
    for name in CODE:
        rel = f"python/sglang/srt/{name}.py"
        # Read only the public pinned blob, never uncommitted files or private notes.
        text = subprocess.check_output(["git", "show", f"{rev}:{rel}"], cwd=ROOT / "upstream/sglang").decode()
        docs.append(dict(doc_id=f"sglang-{Path(name).name}", split="pilot", domain="code",
                         source=f"https://github.com/sgl-project/sglang/blob/{rev}/{rel}", text=text[:120000]))
    body = "".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in docs).encode()
    data = gzip.compress(body, mtime=0)
    index = dict(sha256=hashlib.sha256(data).hexdigest(), documents=[
        dict(doc_id=d["doc_id"], split=d["split"], domain=d["domain"], source=d["source"],
             text_sha256=digest(d["text"])) for d in docs])
    if INDEX.exists() and json.loads(INDEX.read_text()) != index:
        raise ValueError("Source drift: do not overwrite the locked pilot")
    CORPUS.write_bytes(data)
    if not INDEX.exists():
        INDEX.write_text(json.dumps(index, indent=2) + "\n")


def documents():
    index = json.loads(INDEX.read_text())
    if sha256(CORPUS) != index["sha256"]:
        raise ValueError("Wrong teacher corpus")
    with gzip.open(CORPUS, "rt", encoding="utf-8") as stream:
        docs = [json.loads(row) for row in stream]
    if (len(docs) != 34 or len({d["doc_id"] for d in docs}) != 34
            or len({digest(d["text"]) for d in docs}) != 34
            or sum(d["split"] == "smoke" for d in docs) != 2):
        raise ValueError("Missing or repeated document")
    for doc, expected in zip(docs, index["documents"], strict=True):
        if dict(doc_id=doc["doc_id"], split=doc["split"], domain=doc["domain"],
                source=doc["source"], text_sha256=digest(doc["text"])) != expected:
            raise ValueError("Document mismatch")
    return docs


def prepare(docs, encode, forbidden):
    """Tokenize each document once before slicing. Do not pad or concatenate."""
    seen = set()
    samples = []
    for doc in docs:
        ids = encode(doc["text"])
        if len(ids) < max(LENGTHS) + STEPS:
            raise ValueError(f"Short document: {doc['doc_id']} ({len(ids)})")
        if any(type(t) is not int or t < 0 or t in forbidden for t in ids[:max(LENGTHS) + STEPS]):
            raise ValueError(f"Invalid or special token in {doc['doc_id']}")
        for length in LENGTHS:
            prompt, target = ids[:length], ids[length:length + STEPS]
            key = digest(prompt)
            if key in seen:
                raise ValueError("Duplicate prompt")
            seen.add(key)
            meta = dict(doc_id=doc["doc_id"], prompt_id=f"{doc['doc_id']}:{length}",
                        split=doc["split"], domain=doc["domain"], length=length,
                        task="continuation", answer_offset=length, input_ids_hash=key,
                        target_ids=target, scorer_version=1)
            samples.append((meta, prompt))
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--preview-tokenizer", type=Path, help="CPU length check only, never used for scoring")
    args = parser.parse_args()
    if args.build:
        build()
    docs = documents()
    print("Verified", len(docs), "documents", sha256(CORPUS))
    if args.preview_tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(args.preview_tokenizer))
        special = {k for k, v in tok.get_added_tokens_decoder().items() if v.special}
        samples = prepare(docs, lambda text: tok.encode(text, add_special_tokens=False).ids, special)
        preview = ROOT / "results" / "teacher-preview"
        preview.mkdir(parents=True, exist_ok=True)
        payload = dict(preview_only=True, tokenizer_sha256=sha256(args.preview_tokenizer),
                       corpus_sha256=sha256(CORPUS), cases=[m for m, _ in samples])
        (preview / "preview.json").write_text(json.dumps(payload, indent=2) + "\n")
        print("Preview only:", len(samples), "samples;", STEPS, "targets each;", preview)
