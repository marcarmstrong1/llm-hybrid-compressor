"""Where does hybrid-v2 compress time go? Stage timing plus a categorized GPU kernel profile.

    python bench/profile_v2.py [--model M] [--batch B] [--file F] [--bytes N]
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from gpu import claim_idle_gpu  # noqa: E402

CATS = [  # first match wins
    ("lookup kernel", ("_fused_lookup",)),
    ("attention", ("flash", "fmha", "attention", "sdpa", "efficient_attention")),
    ("GEMM", ("gemm", "cutlass", "xmma", "nvjet", "cublas", "matmul", "splitk")),
    ("norm / rope / act", ("rms", "norm", "rotary", "silu", "mul", "add", "pow", "rsqrt", "mean", "neg", "cat")),
    ("copy / index / cache", ("copy", "index", "gather", "scatter", "fill", "cast", "contiguous", "where")),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--file", default="unseen/arxiv_2026_12.txt")
    ap.add_argument("--bytes", type=int, default=0)
    args = ap.parse_args()
    claim_idle_gpu()
    import torch
    from torch.profiler import ProfilerActivity, profile

    from llm_compressor.v2 import engine as E
    from llm_compressor.v2 import rans
    from llm_compressor.v2.codec import HybridV2

    data = (HERE / "data" / args.file).read_bytes()
    if args.bytes:
        data = data[:args.bytes]
    codec = HybridV2(model_id=args.model, batch=args.batch, mode="graph", cdf="triton", attn_bucket=128)
    eng = codec.engine
    codec.compress(data[:20_000])

    timers = defaultdict(float)
    real_encode, real_wave, real_tok = rans.encode, eng._encode_wave, eng.tokenize

    def t_encode(*a, **k):
        t = time.perf_counter()
        r = real_encode(*a, **k)
        timers["rans.encode (CPU)"] += time.perf_counter() - t
        return r

    def t_wave(*a, **k):
        t = time.perf_counter()
        r = real_wave(*a, **k)
        timers["encode_wave total"] += time.perf_counter() - t
        return r

    def t_tok(*a, **k):
        t = time.perf_counter()
        r = real_tok(*a, **k)
        timers["tokenize"] += time.perf_counter() - t
        return r

    E.rans.encode = t_encode
    eng._encode_wave = t_wave
    eng.tokenize = t_tok
    t0 = time.perf_counter()
    codec.compress(data)
    total = time.perf_counter() - t0
    E.rans.encode, eng._encode_wave, eng.tokenize = real_encode, real_wave, real_tok
    timers["GPU step loop (encode_wave - rans.encode)"] = timers["encode_wave total"] - timers["rans.encode (CPU)"]
    timers["other (scout, zstd, container)"] = total - timers["encode_wave total"] - timers["tokenize"]
    stages = {k: round(v, 2) for k, v in timers.items()}
    print(f"compress {len(data):,} bytes in {total:.1f}s ({len(data) / total / 1e3:.1f} KB/s)")
    for k, v in stages.items():
        print(f"  {v:7.2f}s  {100 * v / total:5.1f}%  {k}")

    # Kernel profile at mid-segment, eager (same kernels as graph replay, minus launch overhead).
    L = codec.last_stats["seg_len"]
    eng.mode = "eager"
    B = eng.batch
    with torch.inference_mode(), E.pinned_numerics():
        eng._ensure_cache(L)
        eng.cache.reset()
        inp = torch.full((B, 1), eng.start_id, device="cuda")
        z = torch.zeros(B, dtype=torch.int64, device="cuda")
        for t in range(L // 2):
            eng._step(inp, t, z, z)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for t in range(L // 2, L // 2 + 20):
                eng._step(inp, t, z, z)
            torch.cuda.synchronize()
    ev = prof.key_averages()
    tot = sum(e.device_time_total for e in ev)
    cats = defaultdict(float)
    for e in ev:
        name = e.key.lower()
        cat = next((c for c, keys in CATS if any(k in name for k in keys)), "other")
        cats[cat] += e.device_time_total
    print(f"\nGPU kernel time per step at t={L // 2} (seg {L}, B={B}): {tot / 20 / 1000:.2f} ms")
    for c, v in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"  {100 * v / tot:5.1f}%  {v / 20 / 1000:6.3f} ms  {c}")
    print("top kernels:")
    for e in sorted(ev, key=lambda e: -e.device_time_total)[:8]:
        print(f"  {100 * e.device_time_total / tot:5.1f}%  {e.key[:100]}")

    # Graph replay wall time per step (to see launch overhead removed).
    eng.mode = "graph"
    steps = codec.last_stats["tokens"] / max(codec.last_stats["waves"], 1) / B
    out = HERE / "results" / f"profile_v2_{args.model.split('/')[-1]}_B{B}.json"
    out.write_text(json.dumps({"stages_s": stages, "total_s": total, "bytes": len(data),
                               "kernel_ms_per_step": tot / 20 / 1000,
                               "kernel_categories_pct": {c: 100 * v / tot for c, v in cats.items()},
                               "mean_tokens_per_lane_per_wave": steps}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
