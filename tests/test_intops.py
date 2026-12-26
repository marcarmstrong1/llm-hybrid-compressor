"""Exactness of the portable integer primitives: each must match a pure-Python big-integer reference,
and the CPU and GPU results must be identical."""
import math
import os

import pytest
import torch

from llm_compressor.portable import intops as I

GPU = os.environ.get("RUN_GPU") == "1" and torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda"] if GPU else [])


def _rand(shape, lo, hi, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(lo, hi, shape, generator=g, dtype=torch.int64)


@pytest.mark.parametrize("dev", DEVICES)
def test_round_shift_matches_python(dev):
    x = _rand((4000,), -(1 << 40), 1 << 40)
    s = _rand((4000,), -3, 40, seed=1)
    got = I.round_shift(x.to(dev), s.to(dev)).cpu().tolist()
    want = [(a << -b) if b < 0 else ((a + (1 << (b - 1))) >> b if b > 0 else a) for a, b in zip(x.tolist(), s.tolist())]
    assert got == want


@pytest.mark.parametrize("dev", DEVICES)
def test_bitlen_isqrt_exact(dev):
    x = torch.cat([_rand((3000,), 0, 1 << 62), torch.tensor([0, 1, 2, 3, 4, (1 << 62) - 1, 1 << 52, (1 << 53) + 1])])
    bl = I.bitlen(x.to(dev)).cpu().tolist()
    assert bl == [int(v).bit_length() for v in x.tolist()]
    sq = I.isqrt(x.to(dev)).cpu().tolist()
    assert sq == [math.isqrt(int(v)) for v in x.tolist()]


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("wbits", [8, 16])
@pytest.mark.parametrize("backend", ["limb", "fp64"])
def test_imatmul_exact(dev, wbits, backend):
    M, K, N = 37, 1000, 77
    x = _rand((M, K), -I.Q16_MAX, I.Q16_MAX + 1)
    wmax = 127 if wbits == 8 else I.Q16_MAX
    w = _rand((N, K), -wmax, wmax + 1, seed=2)
    ref = x @ w.t()  # CPU int64 matmul: exact
    got = I.imatmul(x.to(dev), I.IntWeight(w, wbits).to(dev), backend=backend, check=True).cpu()
    assert torch.equal(got, ref)


@pytest.mark.parametrize("dev", DEVICES)
def test_quant_po2_bounds(dev):
    x = torch.cat([_rand((50, 300), -(1 << 30), 1 << 30), _rand((5, 300), -5, 6)])
    x[0, 0] = I.Q16_MAX + 1
    q, r = I.quant_po2(x.to(dev))
    q, r = q.cpu(), r.cpu()
    assert q.abs().max() <= I.Q16_MAX
    assert torch.equal(q, I.round_shift(x, r))
    # minimal: one shift less would overflow (unless r == 0)
    m = x.abs().amax(-1, keepdim=True)
    assert bool(((r == 0) | (I.round_shift(m, r - 1) > I.Q16_MAX)).all())


@pytest.mark.parametrize("dev", DEVICES)
def test_exp2_neg_against_mpmath(dev):
    import mpmath
    mpmath.mp.prec = 100
    t = torch.cat([-_rand((2000,), 0, 40 << 20), torch.tensor([0, -1, -(1 << 20), -(62 << 20), -(63 << 20)])])
    got = I.exp2_neg(t.to(dev)).cpu()
    want = torch.tensor([float(mpmath.power(2, mpmath.mpf(v) / (1 << 20)) * (1 << 30)) for v in t.tolist()],
                        dtype=torch.float64)
    assert (got.double() - want).abs().max() <= 2.0  # table rounding: within 2 units of Q.30
    if dev != "cpu":
        assert torch.equal(got, I.exp2_neg(t))
