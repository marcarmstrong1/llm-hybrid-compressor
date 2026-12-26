"""Portable integer model: exact across backends and devices, valid frequency tables.

CPU tests need the cached SmolLM2-135M checkpoint (HF_HUB_OFFLINE=1 works) and are skipped
without it. The GPU comparison runs with RUN_GPU=1 and claims an idle GPU.
"""
import os

import pytest

MODEL = "HuggingFaceTB/SmolLM2-135M"
os.environ.setdefault("USE_HUB_KERNELS", "NO")


@pytest.fixture(scope="module")
def setup():
    if os.environ.get("RUN_GPU") == "1":
        from hzip.gpu import claim_idle_gpu
        claim_idle_gpu()
    import torch
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL)
    except Exception as e:  # not cached
        pytest.skip(f"{MODEL} not available: {e}")
    from llm_compressor.portable.model import IntLM
    text = open(os.path.join(os.path.dirname(__file__), "..", "news_2025.txt"), encoding="utf-8").read()[:1500]
    ids = torch.tensor(tok(text + " Ünïcödé — 日本語")["input_ids"][:96])[None]
    cpu = IntLM(MODEL, device="cpu", check=True, max_pos=128)
    return torch, IntLM, cpu, ids


def test_freqs_valid(setup):
    torch, _, cpu, ids = setup
    f = cpu.freqs(cpu.forward_logits(ids))
    assert f.dtype == torch.int64
    assert bool((f >= 1).all())
    assert bool((f.sum(-1) == (1 << 28)).all())


def test_cpu_backends_identical(setup):
    torch, _, cpu, ids = setup
    a = cpu.freqs(cpu.forward_logits(ids))
    cpu.backend = "limb"
    try:
        b = cpu.freqs(cpu.forward_logits(ids))
    finally:
        cpu.backend = "fp64"
    assert torch.equal(a, b)


def test_prefix_consistent(setup):
    """Causality in exact arithmetic: a prefix's tables equal the full run's first rows."""
    torch, _, cpu, ids = setup
    full = cpu.freqs(cpu.forward_logits(ids))
    pre = cpu.freqs(cpu.forward_logits(ids[:, :40]))
    assert torch.equal(full[:, :40], pre)


@pytest.mark.skipif(os.environ.get("RUN_GPU") != "1", reason="set RUN_GPU=1")
def test_gpu_matches_cpu(setup):
    torch, IntLM, cpu, ids = setup
    gpu = IntLM(MODEL, device="cuda", check=True, max_pos=128)
    assert torch.equal(gpu.freqs(gpu.forward_logits(ids)).cpu(), cpu.freqs(cpu.forward_logits(ids)))
