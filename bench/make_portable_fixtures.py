"""Make the portable (container v4) fixtures used by the cross-machine check (bench/colab_portable.ipynb).

Portable archives are the same bytes whether encoded on a CPU or any GPU, so these can be made on the
CPU. Writes bench/fixtures/portable/: <name>.txt (input), <name>.hz (archive), manifest.json (sha256 of
both, the model, the spec string and fingerprint).

    HF_HUB_OFFLINE=1 .venv/bin/python bench/make_portable_fixtures.py [--device cpu]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("USE_HUB_KERNELS", "NO")

MODEL = "Qwen/Qwen2.5-0.5B"   # not gated: Colab needs no Hugging Face login
BATCH = 4


def inputs():
    news = (ROOT / "news_2025.txt").read_bytes()
    return {
        "news_2k": news[:2048],
        "unicode": ("Caf\u00e9 na\u00efve \u2014 \u201cquotes\u201d, \u65e5\u672c\u8a9e, emoji \U0001F600. "
                    "Lossless compression with a language model, decoded on another machine.\n").encode() * 3,
        "mixed": news[2048:3072] + bytes(range(256)) * 4 + news[3072:3584],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(ROOT / "bench" / "fixtures" / "portable"))
    a = ap.parse_args()
    if a.device != "cpu":
        from hzip.gpu import claim_idle_gpu
        claim_idle_gpu()
    from llm_compressor.v2.codec import HybridV2
    codec = HybridV2(model_id=MODEL, batch=BATCH, portable=True, device=a.device, max_seg_len=2048)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"model": MODEL, "batch": BATCH, "spec": codec.engine.spec_string,
                "fingerprint": f"{codec.engine.fingerprint:08x}", "made_on": a.device, "files": {}}
    for name, data in inputs().items():
        t = time.time()
        blob = codec.compress(data)
        assert codec.decompress(blob) == data
        (out / f"{name}.txt").write_bytes(data)
        (out / f"{name}.hz").write_bytes(blob)
        manifest["files"][name] = {"bytes": len(data), "archive_bytes": len(blob),
                                   "bpb": round(8 * len(blob) / len(data), 4),
                                   "sha256_input": hashlib.sha256(data).hexdigest(),
                                   "sha256_archive": hashlib.sha256(blob).hexdigest(),
                                   "stats": codec.last_stats}
        print(f"{name}: {len(data)} -> {len(blob)} bytes ({8 * len(blob) / len(data):.3f} bpb), "
              f"{time.time() - t:.0f} s", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
