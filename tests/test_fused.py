"""Fused Triton lookup kernel: self-consistency of the encode and decode lookups (GPU, RUN_GPU=1)."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

pytestmark = pytest.mark.skipif(os.environ.get("RUN_GPU") != "1", reason="set RUN_GPU=1")


@pytest.fixture(scope="module")
def torch_cuda():
    from gpu import claim_idle_gpu
    claim_idle_gpu()
    import torch
    return torch


@pytest.mark.parametrize("V", [1000, 2048, 50257, 128256, 151936])
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_encode_decode_lookups_agree(torch_cuda, V, dtype):
    torch = torch_cuda
    from llm_compressor.v2.fused import FusedLookup
    B, prec = 16, 28
    M = 1 << prec
    g = torch.Generator(device="cuda").manual_seed(V)
    logits = (torch.randn(B, V, device="cuda", generator=g) * torch.linspace(0.1, 12, B, device="cuda")[:, None])
    logits[0] = 0.0          # uniform row
    logits[1, 7] = 1e4       # one-hot row
    logits = logits.to(getattr(torch, dtype))
    fl = FusedLookup(B, "cuda", prec)
    tgt = torch.randint(0, V, (B,), device="cuda", generator=g)
    tgt[1] = 7
    zeros = torch.zeros(B, dtype=torch.int64, device="cuda")
    t_start, t_freq, *_rest, total = [x.clone() for x in fl(logits, tgt, zeros)]
    assert (total == M).all()
    assert (t_freq >= 1).all() and (t_start + t_freq <= M).all()
    # Decoding any slot inside [t_start, t_start + t_freq) must return the same symbol and interval.
    for frac in (0.0, 0.5, 0.999999):
        slot = t_start + (t_freq.double() * frac).long().clamp(max=t_freq - 1)
        _, _, sym, s_start, s_freq, _ = fl(logits, zeros, slot)
        assert torch.equal(sym, tgt) and torch.equal(s_start, t_start) and torch.equal(s_freq, t_freq)
    # Determinism: a second call gives identical results.
    again = fl(logits, tgt, zeros)
    assert torch.equal(again[0], t_start) and torch.equal(again[1], t_freq)


def test_frequencies_track_probabilities(torch_cuda):
    torch = torch_cuda
    from llm_compressor.v2.fused import FusedLookup
    B, V, prec = 4, 5000, 28
    logits = torch.randn(B, V, device="cuda") * 4
    fl = FusedLookup(B, "cuda", prec)
    zeros = torch.zeros(B, dtype=torch.int64, device="cuda")
    p = torch.softmax(logits.double(), -1)
    for _ in range(5):
        tgt = torch.randint(0, V, (B,), device="cuda")
        _, t_freq, *_ = fl(logits, tgt, zeros)
        q = t_freq.double() / (1 << prec)
        ptgt = p.gather(1, tgt[:, None])[:, 0]
        assert ((q - ptgt).abs() <= 1e-5 + 1e-3 * ptgt).all()
