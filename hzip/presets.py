"""Named configurations. Each fixes everything the archive depends on, so a preset is reproducible.

Measured on an RTX 6000 Ada (bench/pareto.py, full arXiv Dec-2026 abstracts, 1.38 MB):

    fast      Qwen2.5-0.5B, B=256   0.99 BPC   ~140 KB/s
    balanced  Llama-3.2-1B, B=256   0.93 BPC   ~85 KB/s
    max       Llama-3.1-8B, B=64    0.80 BPC   ~7 KB/s
"""
ENGINE = dict(mode="graph", cdf="triton", attn_bucket=128)

PRESETS = {
    "fast": dict(model_id="Qwen/Qwen2.5-0.5B", batch=256, **ENGINE),
    "balanced": dict(model_id="meta-llama/Llama-3.2-1B", batch=256, **ENGINE),
    "max": dict(model_id="meta-llama/Llama-3.1-8B", batch=64, **ENGINE),
}
DEFAULT = "balanced"

DESCRIPTIONS = {
    "fast": "Qwen2.5-0.5B, batch 256: ~140 KB/s, ~1.0 BPC on unseen text",
    "balanced": "Llama-3.2-1B, batch 256: ~85 KB/s, ~0.93 BPC on unseen text",
    "max": "Llama-3.1-8B, batch 64: ~7 KB/s, ~0.80 BPC on unseen text (needs ~31 GB VRAM)",
}
