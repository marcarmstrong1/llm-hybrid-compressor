"""Named configurations. Each fixes everything the archive depends on, so a preset is reproducible.

Measured on an RTX 6000 Ada (bench/pareto.py, full arXiv Dec-2026 abstracts, 1.38 MB):

    fast      Qwen2.5-0.5B, B=256   0.99 BPC   ~140 KB/s
    balanced  Llama-3.2-1B, B=256   0.93 BPC   ~85 KB/s
    max       Llama-3.1-8B, B=64    0.80 BPC   ~7 KB/s
    portable  Llama-3.2-1B, B=256   0.93 BPC   ~50 KB/s   integer engine (container v4): the archive
              decodes bit-exactly on any CPU or GPU, not only on the machine that made it (default)
    portable-fast  Qwen2.5-0.5B, B=256   0.99 BPC  ~100 KB/s   integer engine; no Hub login needed
"""
ENGINE = dict(mode="graph", cdf="triton", attn_bucket=128)

PRESETS = {
    "fast": dict(model_id="Qwen/Qwen2.5-0.5B", batch=256, **ENGINE),
    "balanced": dict(model_id="meta-llama/Llama-3.2-1B", batch=256, **ENGINE),
    "max": dict(model_id="meta-llama/Llama-3.1-8B", batch=64, **ENGINE),
    "portable": dict(model_id="meta-llama/Llama-3.2-1B", batch=256, portable=True),
    "portable-fast": dict(model_id="Qwen/Qwen2.5-0.5B", batch=256, portable=True),
}
# Portable by default: its archives decode on any machine, at the same density as `balanced`.
DEFAULT = "portable"

DESCRIPTIONS = {
    "portable": "Llama-3.2-1B integer engine, batch 256: ~50 KB/s, ~0.93 BPC; decodes on any CPU or GPU",
    "portable-fast": "Qwen2.5-0.5B integer engine, batch 256: ~100 KB/s, ~0.99 BPC; any CPU or GPU, no login",
    "fast": "Qwen2.5-0.5B, batch 256: ~140 KB/s, ~1.0 BPC on unseen text",
    "balanced": "Llama-3.2-1B, batch 256: ~85 KB/s, ~0.93 BPC on unseen text",
    "max": "Llama-3.1-8B, batch 64: ~7 KB/s, ~0.80 BPC on unseen text (needs ~31 GB VRAM)",
}
