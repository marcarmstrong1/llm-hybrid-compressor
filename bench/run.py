"""Benchmark runner.

    python bench/run.py --codec zstd-19 xz-9e brotli-11            # every corpus file
    python bench/run.py --codec hybrid-v1 --files unseen/news_2025.txt --max-bytes 16384

Results are appended as JSON lines to bench/results/results.jsonl.
BPC = 8 * compressed_bytes / original_bytes (bits per input byte, which is the paper's BPC for ASCII).
"""
import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
DATA = ROOT / "data"
RESULTS = ROOT / "results"

WARMUP_TEXT = (
    b"On a grey morning the harbour pilot climbed aboard, checked the charts twice, and told the "
    b"captain that the channel had shifted since spring. Nobody argued; the tide was already turning, "
    b"and the cargo of citrus, machine parts and forty crates of books would not wait for better luck.")

DEFAULT_FILES = [
    "unseen/news_2025.txt", "unseen/arxiv_2026_12.txt", "enwik/enwik8_1M",
    "canterbury/alice29.txt", "canterbury/asyoulik.txt", "canterbury/lcet10.txt",
    "canterbury/plrabn12.txt", "canterbury/xargs.1", "canterbury/kennedy.xls",
    "canterbury/ptt5", "canterbury/sum",
]


def git_rev():
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, cwd=ROOT.parent).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "llm_compressor"],
                               capture_output=True, text=True, cwd=ROOT.parent).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "?"


def env_info(gpu):
    info = {"python": platform.python_version(), "git": git_rev(), "host_cpu": platform.processor()}
    try:
        import torch
        import transformers
        info.update(torch=torch.__version__, cuda=torch.version.cuda,
                    transformers=transformers.__version__)
    except ImportError:
        pass
    if gpu:
        info["gpu"] = gpu["name"]
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codec", nargs="+", required=True)
    ap.add_argument("--files", nargs="+", default=DEFAULT_FILES, help="paths relative to bench/data")
    ap.add_argument("--max-bytes", type=int, default=None, help="truncate each input to N bytes")
    ap.add_argument("--model", default=None, help="model id for GPU codecs")
    ap.add_argument("--tag", default="", help="free-form label stored with each result")
    ap.add_argument("--batch", type=int, default=None, help="v2: lanes per wave")
    ap.add_argument("--seg-len", default=None, help="v2: tokens per segment, or 'auto'")
    ap.add_argument("--max-seg-len", type=int, default=None, help="v2: cap for auto seg-len")
    ap.add_argument("--mode", default=None, choices=["eager", "graph", "inductor"],
                    help="v2 execution mode")
    ap.add_argument("--attn-bucket", type=int, default=None, help="v2: attention length bucket (0=off)")
    ap.add_argument("--cdf", default=None, choices=["torch", "triton"], help="v2: CDF implementation")
    ap.add_argument("--verify", action="store_true", help="v2: decode each wave at encode time")
    args = ap.parse_args()

    from adapters import ALL_CODECS  # noqa: E402
    gpu = None
    if any(ALL_CODECS[c].uses_gpu for c in args.codec):
        from gpu import claim_idle_gpu
        gpu = claim_idle_gpu()

    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "results.jsonl"
    env = env_info(gpu)

    for cname in args.codec:
        cls = ALL_CODECS[cname]
        t0 = time.perf_counter()
        kw = {}
        if cls.uses_gpu and args.model:
            kw["model"] = args.model
        if cname == "hybrid-v2":
            for k, v in (("batch", args.batch), ("max_seg_len", args.max_seg_len)):
                if v is not None:
                    kw[k] = v
            if args.seg_len is not None:
                kw["seg_len"] = args.seg_len if args.seg_len == "auto" else int(args.seg_len)
            if args.mode:
                kw["mode"] = args.mode
            if args.attn_bucket is not None:
                kw["attn_bucket"] = args.attn_bucket
            if args.cdf:
                kw["cdf"] = args.cdf
            if args.verify:
                kw["verify"] = True
        codec = cls(**kw)
        load_s = time.perf_counter() - t0
        if cls.uses_gpu:  # warm-up (torch.compile etc.), timed separately
            t0 = time.perf_counter()
            # Must be varied prose: repetitive text is routed to zstd by the Scout and skips the GPU.
            codec.decompress(codec.compress(WARMUP_TEXT))
            warm_s = time.perf_counter() - t0
        else:
            warm_s = 0.0

        for rel in args.files:
            path = DATA / rel
            if not path.exists():
                print(f"skip {rel} (missing)", file=sys.stderr)
                continue
            data = path.read_bytes()[: args.max_bytes] if args.max_bytes else path.read_bytes()
            rec = {"time": datetime.datetime.now().isoformat(timespec="seconds"),
                   "codec": cname, "params": codec.params(), "file": rel,
                   "bytes_in": len(data), "truncated": args.max_bytes is not None
                   and len(data) < path.stat().st_size, "tag": args.tag, "env": env,
                   "load_s": round(load_s, 2), "warmup_s": round(warm_s, 2)}
            try:
                if cls.uses_gpu:
                    import torch
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                blob = codec.compress(data)
                tc = time.perf_counter() - t0
                t0 = time.perf_counter()
                restored = codec.decompress(blob)
                td = time.perf_counter() - t0
                rec.update(bytes_out=len(blob), bpc=round(8 * len(blob) / max(len(data), 1), 4),
                           ratio=round(len(data) / max(len(blob), 1), 3),
                           compress_s=round(tc, 3), decompress_s=round(td, 3),
                           compress_MBps=round(len(data) / tc / 1e6, 6),
                           decompress_MBps=round(len(data) / td / 1e6, 6),
                           roundtrip=restored == data)
                if not rec["roundtrip"]:
                    n = next((i for i, (a, b) in enumerate(zip(data, restored)) if a != b),
                             min(len(data), len(restored)))
                    rec["first_mismatch"] = n
                    rec["restored_len"] = len(restored)
                if hasattr(codec, "last_stats"):
                    rec["route_stats"] = codec.last_stats
                if cls.uses_gpu:
                    rec["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"{type(e).__name__}: {e}"
            with out_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            short = {k: rec.get(k) for k in ("codec", "file", "bytes_in", "bytes_out", "bpc",
                                              "compress_MBps", "decompress_MBps", "roundtrip",
                                              "error")}
            print(json.dumps(short), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
