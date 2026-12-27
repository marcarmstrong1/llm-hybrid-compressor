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


@pytest.mark.skipif(not GPU, reason="set RUN_GPU=1")
@pytest.mark.parametrize("impl", ["tc", "simt"])
@pytest.mark.parametrize("R,KVH,L", [(4, 8, 1), (4, 8, 37), (7, 2, 300), (4, 3, 1024), (15, 1, 129)])
def test_attn_decode_kernel_matches_reference(R, KVH, L, impl):
    from llm_compressor.portable import kernels as K
    from llm_compressor.portable import model as M
    torch.manual_seed(L)
    B, d, S = 3, 64, 1100
    dev = "cuda"
    # realistic magnitudes at F_H = 20: q, k up to ~2^7, v up to ~2^5, with outlier rows
    q = (torch.randn(B, KVH, R, d, dtype=torch.float64) * (1 << 22)).long()
    q[0, 0, 0] *= 64
    k = (torch.randn(B, KVH, S, d, dtype=torch.float64) * (1 << 23)).long()
    k[:, :, 5] *= 100
    v = (torch.randn(B, KVH, S, d, dtype=torch.float64) * (1 << 21)).long()
    v[:, :, 9, 0] = 32639 << 15                     # the largest value the spec allows: rv = 15
    v[:, :, 9, 1] = -(32639 << 15)
    qq, rq = I.quant_po2(q)
    kq, rk = I.quant_po2(k)
    vq, rv = I.quant_po2(v)
    assert int(rv.max()) == 15
    cl = M.mp_const(lambda mp: mp.log(mp.e, 2) / mp.sqrt(d), 30)
    lb = I.ceil_sqrt_int(576 * d)
    ref = M.attend(qq, rq, kq[:, :, :L], rk[:, :, :L], vq[:, :, :L], rv[:, :, :L], None, cl, lb)
    got = K.attn_decode(qq.to(dev), rq.to(dev), kq.to(torch.int16).to(dev).contiguous(),
                        rk.to(torch.int8).to(dev).contiguous(), vq.to(torch.int16).to(dev).contiguous(),
                        rv.to(torch.int8).to(dev).contiguous(), torch.tensor([L], device=dev), cl, lb,
                        impl=impl)
    assert torch.equal(got.cpu(), ref)


def _intlm_stub(**kw):
    from llm_compressor.portable import model as M
    lm = object.__new__(M.IntLM)
    lm.backend, lm.check, lm.l2e = "fp64", True, I.log2e_q30()
    lm.set_kernel_level(0)
    for k, v in kw.items():
        setattr(lm, k, v)
    return lm


@pytest.mark.skipif(not GPU, reason="set RUN_GPU=1")
@pytest.mark.parametrize("wbits,bias", [(16, False), (16, True), (8, False)])
def test_limb_linear_kernel_matches_reference(wbits, bias):
    from llm_compressor.portable import kernels as K
    from llm_compressor.portable import model as M
    torch.manual_seed(wbits + bias)
    Mr, Kd, N = 70, 900, 333
    w = (torch.randn(N, Kd) * 0.05).to(torch.bfloat16)
    w[3, 7] = 4.0                                   # an outlier weight
    wq, m_c, ke = M.quant_rows(w, wbits)
    b = M.to_fixed((torch.randn(N) * 0.3).to(torch.bfloat16), M.F_H) if bias else None
    p = {"W": I.IntWeight(wq, wbits), "m": m_c, "ke": ke, "b": b}
    x = (torch.randn(Mr, Kd, dtype=torch.float64) * (1 << M.F_H)).long()
    x[0] *= 300                                     # an outlier row
    x[1] = 0                                        # an all-zero row
    x[2, :5] = 1                                    # a tiny row (r = 0)
    ref = _intlm_stub()._qlinear(x, M.F_H, p)
    pd = {"W": p["W"].to("cuda"), "m": m_c.cuda(), "ke": ke.cuda(), "b": b.cuda() if bias else None}
    got = K.limb_linear(x.cuda(), M.F_H, pd, M.F_H)
    assert torch.equal(got.cpu(), ref)


@pytest.mark.skipif(not GPU, reason="set RUN_GPU=1")
def test_freqs_cdf_kernel_matches_reference():
    from llm_compressor.portable import kernels as K
    from llm_compressor.portable import model as M
    torch.manual_seed(0)
    B, V = 6, 50001
    lg = (torch.randn(B, V, dtype=torch.float64) * 4 * (1 << M.F_H)).long()
    lg[1, 10] = lg[1, 4000] = lg[1].max() + 12345   # exact tie: lowest index gets the remainder
    lg[2] = 7                                        # flat row
    lg[3, 20] = lg[3].max() + 1000                   # near-tie: different logits, maybe equal e
    lg[3, 9] = lg[3, 20] - 1
    lg[4, 0] = lg[4].max() + (200 << M.F_H)          # everything else hits the clamp
    lm = _intlm_stub()
    ref = torch.nn.functional.pad(lm.freqs(lg, 28).cumsum(-1), (1, 0))
    got = K.freqs_cdf(lg.cuda(), lm.l2e, 32 << M.F_H, 28)
    assert torch.equal(got.cpu(), ref)
    assert (ref[:, -1] == 1 << 28).all()


@pytest.mark.skipif(not GPU, reason="set RUN_GPU=1")
@pytest.mark.parametrize("V", [50001, 1024, 1000, 2049])
def test_freqs_lookup_kernel_matches_cdf(V):
    """The CDF-free lookup gives exactly what the coder reads from the CDF: for encode, (start, freq)
    of the symbol; for decode, the symbol whose range holds the slot (searchsorted right - 1)."""
    from llm_compressor.portable import kernels as K
    from llm_compressor.portable import model as M
    torch.manual_seed(V)
    B = 6
    lg = (torch.randn(B, V, dtype=torch.float64) * 4 * (1 << M.F_H)).long()
    lg[1, 10] = lg[1, V - 1] = lg[1].max() + 12345   # tie: the remainder goes to the lowest index
    lg[2] = 7                                        # flat row
    lg[4, 0] = lg[4].max() + (200 << M.F_H)          # all the mass on symbol 0
    lg[5, V - 1] = lg[5].max() + (200 << M.F_H)      # ... on the last symbol
    lm = _intlm_stub()
    cdf = torch.nn.functional.pad(lm.freqs(lg, 28).cumsum(-1), (1, 0))
    clamp, l2e = 32 << M.F_H, lm.l2e
    for rep in range(8):
        sym = torch.randint(0, V, (B,))
        if rep == 0:
            sym[:] = 0
        if rep == 1:
            sym[:] = V - 1
        if rep == 2:
            sym[:] = min(1023, V - 1)                # last symbol of the first block
        s_ref = cdf.gather(1, sym[:, None])[:, 0]
        f_ref = cdf.gather(1, sym[:, None] + 1)[:, 0] - s_ref
        out = K.freqs_lookup(lg.cuda(), sym.cuda(), l2e, clamp, 28, decode=False)
        assert torch.equal(out[1].cpu(), s_ref) and torch.equal(out[2].cpu(), f_ref)
        # decode: slots at the start, the end and the middle of each symbol's range
        for slot in (s_ref, s_ref + f_ref - 1, s_ref + f_ref // 2):
            d = K.freqs_lookup(lg.cuda(), slot.cuda(), l2e, clamp, 28, decode=True)
            want = torch.searchsorted(cdf, slot[:, None], right=True)[:, 0] - 1
            assert torch.equal(d[0].cpu(), want) and torch.equal(d[0].cpu(), sym)
            assert torch.equal(d[1].cpu(), s_ref) and torch.equal(d[2].cpu(), f_ref)


@pytest.mark.parametrize("dev", DEVICES)
def test_kv_range_flag(dev):
    from llm_compressor.portable import model as M
    lm = _intlm_stub(check=False, kv_flag=torch.zeros((), dtype=torch.int32, device=dev))
    ok = torch.tensor([[32639 << 15, 5]], device=dev)
    lm.kv_quant(ok)
    assert int(lm.kv_flag) == 0
    lm.kv_quant(torch.tensor([[(32639 << 15) + (1 << 14)]], device=dev))  # rounds past 32639 -> shift 16
    assert int(lm.kv_flag) == 1
    lm.kv_quant(ok)
    assert int(lm.kv_flag) == 1                    # sticky until the engine resets it


@pytest.mark.skipif(not GPU, reason="set RUN_GPU=1")
@pytest.mark.parametrize("D", [2048, 896, 4096])
def test_rmsnorm_kernel_matches_reference(D):
    from llm_compressor.portable import kernels as K
    from llm_compressor.portable import model as M
    torch.manual_seed(D)
    g = (1 + 0.3 * torch.randn(D)).to(torch.bfloat16)
    _, ex = torch.frexp(g.double().abs().max())
    Fg = 14 - int(ex)
    gq = M.to_fixed(g, Fg)
    lm = _intlm_stub(eps60=M.mp_const(lambda mp: mp.mpf("1e-5"), 60))
    h = (torch.randn(9, D, dtype=torch.float64) * 3 * (1 << M.F_H)).long()
    h[0] *= 5000                                    # massive activation row
    h[1] = 0
    h[2, 3] = 1
    ref = lm._rmsnorm(h, (gq, Fg))
    got = K.rmsnorm(h.cuda(), (gq.cuda(), Fg), lm.eps60)
    assert torch.equal(got.cpu(), ref)


@pytest.mark.skipif(not GPU, reason="set RUN_GPU=1")
def test_silu_mul_kernel_matches_reference():
    from llm_compressor.portable import kernels as K
    from llm_compressor.portable import model as M
    torch.manual_seed(1)
    inter = 2500
    g = (torch.randn(7, inter, dtype=torch.float64) * 4 * (1 << M.F_H)).long()
    u = (torch.randn(7, inter, dtype=torch.float64) * 4 * (1 << M.F_H)).long()
    g[0, :10] = torch.tensor([0, 1, -1, 40 << M.F_H, -(40 << M.F_H), 32 << M.F_H, -(32 << M.F_H), 5, -5, 100 << M.F_H])
    lm = _intlm_stub()
    ref = lm._silu_mul(g, u)
    got = K.silu_mul(torch.cat([g, u], 1).cuda(), inter, lm.l2e)
    assert torch.equal(got.cpu(), ref)


@pytest.mark.skipif(not GPU, reason="set RUN_GPU=1")
@pytest.mark.parametrize("H,KVH,d,big", [(32, 8, 64, False), (14, 2, 64, False), (8, 2, 128, True)])
def test_rope_quant_cache_kernel_matches_reference(H, KVH, d, big):
    from llm_compressor.portable import kernels as K
    from llm_compressor.portable import model as M
    torch.manual_seed(H + d)
    B, S, P = 5, 40, 17
    ang = torch.rand(S, d // 2, dtype=torch.float64) * 6.3
    cos, sin = (torch.cos(ang) * (1 << 30)).round().long(), (torch.sin(ang) * (1 << 30)).round().long()
    lm = _intlm_stub(d=d, cos=cos, sin=sin, check=False, kv_flag=torch.zeros((), dtype=torch.int32))
    qkv = (torch.randn(B, (H + 2 * KVH) * d, dtype=torch.float64) * 8 * (1 << M.F_H)).long()
    qkv[0, :d] = 0                                  # a zero head
    if big:                                         # a v head past the spec range sets the flag
        qkv[1, (H + KVH) * d] = 2000 << M.F_H
    pos = torch.tensor([P])
    q = qkv[:, :H * d].view(B, 1, H, d)
    k = qkv[:, H * d:(H + KVH) * d].view(B, 1, KVH, d)
    v = qkv[:, (H + KVH) * d:].view(B, 1, KVH, d)
    q, k = lm._rope(q, pos), lm._rope(k, pos)
    kq, rk = lm.kv_quant(k.transpose(1, 2))
    vq, rv = lm.kv_quant(v.transpose(1, 2))
    qq, rq = I.quant_po2(q[:, 0])
    mk = lambda last, dt: torch.full((B, KVH, S, last), 99, dtype=dt, device="cuda")  # noqa: E731
    cache = {"kq": mk(d, torch.int16), "rk": mk(1, torch.int8), "vq": mk(d, torch.int16), "rv": mk(1, torch.int8)}
    flag = torch.zeros((), dtype=torch.int32, device="cuda")
    gq, grq = K.rope_quant_cache(qkv.cuda(), cos.cuda(), sin.cuda(), pos.cuda(), cache, H, KVH, d, flag)
    assert torch.equal(gq.cpu(), qq) and torch.equal(grq.cpu(), rq)
    for name, val in (("kq", kq), ("rk", rk), ("vq", vq), ("rv", rv)):
        c = cache[name].cpu()
        assert torch.equal(c[:, :, P:P + 1], val.to(c.dtype)), name
        assert (c[:, :, :P] == 99).all() and (c[:, :, P + 1:] == 99).all(), name   # nothing else written
    assert int(flag) == int(lm.kv_flag) == int(big)


@pytest.mark.skipif(not GPU, reason="set RUN_GPU=1")
def test_limb_linear_residual():
    from llm_compressor.portable import kernels as K
    from llm_compressor.portable import model as M
    torch.manual_seed(3)
    w = (torch.randn(100, 300) * 0.05).to(torch.bfloat16)
    wq, m_c, ke = M.quant_rows(w, 16)
    p = {"W": I.IntWeight(wq, 16).to("cuda"), "m": m_c.cuda(), "ke": ke.cuda(), "b": None}
    x = (torch.randn(20, 300, dtype=torch.float64) * (1 << M.F_H)).long().cuda()
    res = (torch.randn(20, 100, dtype=torch.float64) * (1 << 30)).long().cuda()
    assert torch.equal(K.limb_linear(x, M.F_H, p, M.F_H, res=res), K.limb_linear(x, M.F_H, p, M.F_H) + res)
