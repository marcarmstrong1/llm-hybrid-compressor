"""Phase 4: characterize same-machine determinism of hybrid-v2.

Compresses the same input under perturbed conditions and checks the archive is byte-identical to a
baseline (identical archive => identical probability tables at every step). Also decodes under load.

    python bench/determinism.py [--model M] [--batch B] [--bytes N]

Results go to bench/results/determinism.json. Uses one idle GPU; the load generator is our own child
process on that same GPU.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from gpu import claim_idle_gpu  # noqa: E402

LOAD = """
import torch, time
a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
t = time.time()
while time.time() - t < {secs}:
    b = a @ a
    torch.cuda.synchronize()
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--bytes", type=int, default=200_000)
    ap.add_argument("--file", default="unseen/arxiv_2026_12.txt")
    args = ap.parse_args()

    gpu = claim_idle_gpu()
    import torch

    from llm_compressor.v2.codec import HybridV2
    data = (HERE / "data" / args.file).read_bytes()[:args.bytes]
    kw = dict(model_id=args.model, batch=args.batch, mode="graph", cdf="triton", attn_bucket=128)
    codec = HybridV2(**kw)
    codec.compress(data[:20_000])  # warm-up

    def digest(b):
        return hashlib.sha256(b).hexdigest()[:16]

    results = []

    def check(name, fn):
        t = time.time()
        try:
            blob = fn()
            ok = blob == base
            note = ""
        except Exception as e:  # noqa: BLE001
            ok, blob, note = False, b"", f"{type(e).__name__}: {e}"
        r = {"condition": name, "identical": ok, "sha": digest(blob), "secs": round(time.time() - t, 1)}
        if note:
            r["error"] = note
        results.append(r)
        print(json.dumps(r), flush=True)

    base = codec.compress(data)
    results.append({"condition": "baseline", "identical": True, "sha": digest(base), "bytes": len(base)})
    print(json.dumps(results[-1]), flush=True)

    check("repeat, same process", lambda: codec.compress(data))

    def fragmented():
        junk = [torch.empty(int(s) << 20, dtype=torch.uint8, device="cuda")
                for s in torch.randint(1, 512, (60,), generator=torch.Generator().manual_seed(0))]
        del junk[::2]
        try:
            return codec.compress(data)
        finally:
            del junk
            torch.cuda.empty_cache()
    check("fragmented allocator (~15 GB live junk)", fragmented)

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu["index"]))

    def under_load():
        p = subprocess.Popen([sys.executable, "-c", LOAD.format(secs=120)], env=env)
        try:
            time.sleep(8)  # let it start saturating the GPU
            return codec.compress(data)
        finally:
            p.kill()
            p.wait()
    check("concurrent GEMM load, same GPU", under_load)

    def decode_under_load():
        p = subprocess.Popen([sys.executable, "-c", LOAD.format(secs=120)], env=env)
        try:
            time.sleep(8)
            assert codec.decompress(base) == data
            return base
        finally:
            p.kill()
            p.wait()
    check("decode under concurrent load", decode_under_load)

    # Host-application settings the engine must be immune to (it pins them while it runs).
    m = torch.backends.cuda.matmul
    host_settings = {
        "matmul.allow_bf16_reduced_precision_reduction=False":
            (lambda: setattr(m, "allow_bf16_reduced_precision_reduction", False),
             lambda: setattr(m, "allow_bf16_reduced_precision_reduction", True)),
        "matmul.allow_tf32=True": (lambda: setattr(m, "allow_tf32", True), lambda: setattr(m, "allow_tf32", False)),
        "flash SDPA disabled": (lambda: torch.backends.cuda.enable_flash_sdp(False),
                                lambda: torch.backends.cuda.enable_flash_sdp(True)),
        "use_deterministic_algorithms(True)": (lambda: torch.use_deterministic_algorithms(True),
                                               lambda: torch.use_deterministic_algorithms(False)),
    }
    for name, (set_, reset) in host_settings.items():
        def flipped(set_=set_, reset=reset):
            set_()
            try:
                c2 = HybridV2(**kw)  # fresh engine: graphs are captured under the host setting
                return c2.compress(data)
            finally:
                reset()
        check(f"host sets {name}", flipped)

    def fresh_process():
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "in", Path(d) / "out.hz"
            src.write_bytes(data)
            kv = [f"{k}={v}" for k, v in kw.items()]
            subprocess.run([sys.executable, str(HERE / "xproc_check.py"), "compress", str(src), str(dst), *kv],
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu["index"])), check=True,
                           capture_output=True)
            return dst.read_bytes()
    del codec
    torch.cuda.empty_cache()
    check("fresh process", fresh_process)

    out = HERE / "results" / f"determinism_{args.model.split('/')[-1]}_B{args.batch}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "batch": args.batch, "bytes": args.bytes,
                               "gpu": gpu["name"], "results": results}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
