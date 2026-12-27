"""Triton kernels for the portable integer engine.

Integer-only, so their results do not depend on the compiler, tile sizes or GPU. Each kernel must
equal its torch reference in ``model.py`` / ``intops.py`` bit for bit (``tests/test_portable.py``).
Triton integer semantics used here: ``>>`` on signed ints is arithmetic (flooring), ``//`` and ``%``
truncate toward zero (so ``_floordiv`` fixes the sign case).
"""
import torch
import triton
import triton.language as tl

from . import intops as I


@triton.jit
def _round_shift(x, s):
    """round(x / 2^s), half up, for 0 <= s <= 62 (tensor s, broadcastable)."""
    sm1 = tl.maximum(s - 1, 0)
    bias = tl.where(s > 0, tl.full(s.shape, 1, tl.int64) << sm1, 0)
    return (x + bias) >> s


@triton.jit
def _floordiv(a, b):
    q = a // b
    r = a % b
    return tl.where((r != 0) & ((r < 0) != (b < 0)), q - 1, q)


@triton.jit
def _exp2_neg(t, T1, T2):
    u = tl.maximum(-t, 0)
    n = u >> 20
    f = u & ((1 << 20) - 1)
    v = (tl.load(T1 + (f >> 10)) * tl.load(T2 + (f & 1023)) + (1 << 29)) >> 30
    return tl.where(n > 62, 0, _round_shift(v, tl.minimum(n, 62)))


@triton.jit
def _attn_decode_kernel(QQ, RQ, KQ, RK, VQ, RV, O, DEN, LEN, T1, T2,
                        cl, lim_base, R,
                        sq_b, sq_h, sq_r, sk_b, sk_h, sk_s, sr_b, sr_h, so_b, so_h, so_r,
                        RP: tl.constexpr, D: tl.constexpr, BS: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    L = tl.load(LEN)
    r_idx = tl.arange(0, RP)
    d_idx = tl.arange(0, D)
    rmask = r_idx < R
    q = tl.load(QQ + b * sq_b + h * sq_h + r_idx[:, None] * sq_r + d_idx[None, :],
                mask=rmask[:, None], other=0).to(tl.int32)                       # (RP, D)
    rq = tl.load(RQ + b * sr_b + h * sr_h + r_idx, mask=rmask, other=0).to(tl.int64)  # (RP,)
    kbase = KQ + b * sk_b + h * sk_h
    vbase = VQ + b * sk_b + h * sk_h
    rkbase = RK + b * (sk_b // D) + h * (sk_h // D)     # rk/rv: (B, KVH, S, 1) contiguous
    rvbase = RV + b * (sk_b // D) + h * (sk_h // D)
    cl64 = tl.full((1,), cl, tl.int64)
    NEG = -(1 << 62)
    # pass 1: exact row max of the scores
    m = tl.full((RP,), NEG, tl.int64)
    for s0 in range(0, L, BS):
        s_idx = s0 + tl.arange(0, BS)
        smask = s_idx < L
        k = tl.load(kbase + s_idx[:, None] * sk_s + d_idx[None, :], mask=smask[:, None], other=0).to(tl.int32)
        rk = tl.load(rkbase + s_idx, mask=smask, other=0).to(tl.int64)
        dot = tl.sum((q[:, None, :] * k[None, :, :]).to(tl.int64), axis=2)          # (RP, BS)
        sc = tl.where(smask[None, :], dot << rk[None, :], NEG)
        m = tl.maximum(m, tl.max(sc, axis=1))
    # pass 2: probabilities and the weighted value sum
    z = tl.maximum(24 - rq, 0)
    e_lim = 40 - rq - z
    lb = tl.full((RP,), lim_base, tl.int64)
    lim = tl.where(e_lim >= 0, lb << tl.maximum(e_lim, 0), _round_shift(lb, tl.maximum(-e_lim, 0)))
    tsh = 50 - rq - z
    num = tl.zeros((RP, D), tl.int64)
    den = tl.zeros((RP,), tl.int64)
    for s0 in range(0, L, BS):
        s_idx = s0 + tl.arange(0, BS)
        smask = s_idx < L
        k = tl.load(kbase + s_idx[:, None] * sk_s + d_idx[None, :], mask=smask[:, None], other=0).to(tl.int32)
        rk = tl.load(rkbase + s_idx, mask=smask, other=0).to(tl.int64)
        dot = tl.sum((q[:, None, :] * k[None, :, :]).to(tl.int64), axis=2)
        sc = dot << rk[None, :]
        delta = _round_shift(sc - m[:, None], z[:, None])
        delta = tl.maximum(delta, -lim[:, None])
        t = _round_shift(delta * cl64, tsh[:, None])
        p = (_exp2_neg(t, T1, T2) + (1 << 14)) >> 15                                # round_shift(., 15)
        p = tl.where(smask[None, :], p, 0)
        v = tl.load(vbase + s_idx[:, None] * sk_s + d_idx[None, :], mask=smask[:, None], other=0).to(tl.int64)
        rv = tl.load(rvbase + s_idx, mask=smask, other=0).to(tl.int64)
        w = v << rv[:, None]                                                        # (BS, D)
        num += tl.sum(p[:, :, None] * w[None, :, :], axis=1)
        den += tl.sum(p, axis=1)
    # The rounding division is left to attn_decode (exact torch integer ops): Triton 3.8 fails to
    # compile an integer // or % on this reduction layout (TritonGPUCoalesce), on every arch.
    tl.store(O + b * so_b + h * so_h + r_idx[:, None] * so_r + d_idx[None, :], num, mask=rmask[:, None])
    tl.store(DEN + (b * tl.num_programs(1) + h) * R + r_idx, den, mask=rmask)


def attn_decode(qq, rq, kq, rk, vq, rv, kv_len, cl, lim_base, BS=None, impl="tc"):
    """Decode-step attention, equal to ``model.attend(..., mask=None)`` over the first kv_len keys.

    qq: (B, KVH, R, d) int64, rq: (B, KVH, R, 1) int64; kq/vq: (B, KVH, S, d) int16 contiguous;
    rk/rv: (B, KVH, S, 1) int8 contiguous; kv_len: int64 tensor of shape (1,) on the device.
    Returns (B, KVH, R, d) int64."""
    B, KVH, R, D = qq.shape
    assert kq.is_contiguous() and vq.is_contiguous() and rk.is_contiguous() and rv.is_contiguous()
    qq = qq.contiguous()
    rq = rq.reshape(B, KVH, R).contiguous()
    o = torch.empty((B, KVH, R, D), dtype=torch.int64, device=qq.device)
    t1, t2 = I.exp_tables_on(qq.device)
    if impl == "tc":   # int8 tensor cores; needs a spare tile row for the ones trick
        kern, RP, BS = _attn_decode_tc_kernel, max(16, triton.next_power_of_2(R + 1)), BS or 32
    else:              # plain CUDA-core reference kernel
        kern, RP, BS = _attn_decode_kernel, triton.next_power_of_2(R), BS or 16
    args = (qq.stride(0), qq.stride(1), qq.stride(2), kq.stride(0), kq.stride(1), kq.stride(2),
            rq.stride(0), rq.stride(1), o.stride(0), o.stride(1), o.stride(2))
    if impl == "tc":
        kern[(B, KVH)](qq, rq, kq, rk, vq, rv, o, kv_len, t1, t2, cl, lim_base, R, *args,
                       RP=RP, D=D, BS=BS, num_warps=4)
        return o
    den = torch.empty((B, KVH, R, 1), dtype=torch.int64, device=qq.device)
    kern[(B, KVH)](qq, rq, kq, rk, vq, rv, o, den, kv_len, t1, t2, cl, lim_base, R, *args,
                   RP=RP, D=D, BS=BS, num_warps=4)
    return torch.div(2 * o + den, 2 * den, rounding_mode="floor")   # = round(num / den), half up


# ---------------------------------------------------------------------------------------------
# tensor-core decode attention: same arithmetic as _attn_decode_kernel, both products on int8 limbs.
# Q.K: q = qh*256 + ql, k = kh*256 + kl (|x| <= Q16_MAX), four int8 dots recombined exactly in int64.
# P.V: p in [0, 2^15] is shifted to p' = p - 2^14 (two int8 limbs), w = vq << rv (|w| < 2^30) is cut
# into four int8 limbs, and sum p*w = sum p'*w + 2^14 * sum w, where sum w comes from a spare tile row
# holding ones. Every int32 accumulator stays below 2^14 * L.

@triton.jit
def _limb_split(x):
    lo = ((x + 128) & 255) - 128
    return (x - lo) >> 8, lo


@triton.jit
def _qk_limbs(qh, ql, kh, kl):
    hh = tl.dot(qh, kh, out_dtype=tl.int32).to(tl.int64)
    mid = tl.dot(qh, kl, out_dtype=tl.int32).to(tl.int64) + tl.dot(ql, kh, out_dtype=tl.int32).to(tl.int64)
    ll = tl.dot(ql, kl, out_dtype=tl.int32).to(tl.int64)
    return (hh << 16) + (mid << 8) + ll


@triton.jit
def _attn_decode_tc_kernel(QQ, RQ, KQ, RK, VQ, RV, O, LEN, T1, T2,
                           cl, lim_base, R,
                           sq_b, sq_h, sq_r, sk_b, sk_h, sk_s, sr_b, sr_h, so_b, so_h, so_r,
                           RP: tl.constexpr, D: tl.constexpr, BS: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    L = tl.load(LEN)
    r_idx = tl.arange(0, RP)
    d_idx = tl.arange(0, D)
    rmask = r_idx < R
    q = tl.load(QQ + b * sq_b + h * sq_h + r_idx[:, None] * sq_r + d_idx[None, :],
                mask=rmask[:, None], other=0).to(tl.int32)                       # (RP, D)
    qh, ql = _limb_split(q)
    qh = qh.to(tl.int8)
    ql = ql.to(tl.int8)
    rq = tl.load(RQ + b * sr_b + h * sr_h + r_idx, mask=rmask, other=0).to(tl.int64)
    kbase = KQ + b * sk_b + h * sk_h
    vbase = VQ + b * sk_b + h * sk_h
    rkbase = RK + b * (sk_b // D) + h * (sk_h // D)
    rvbase = RV + b * (sk_b // D) + h * (sk_h // D)
    cl64 = tl.full((1,), cl, tl.int64)
    NEG = -(1 << 62)
    m = tl.full((RP,), NEG, tl.int64)
    for s0 in range(0, L, BS):
        s_idx = s0 + tl.arange(0, BS)
        smask = s_idx < L
        kt = tl.load(kbase + s_idx[None, :] * sk_s + d_idx[:, None], mask=smask[None, :], other=0).to(tl.int32)
        kh, kl = _limb_split(kt)
        dot = _qk_limbs(qh, ql, kh.to(tl.int8), kl.to(tl.int8))                  # (RP, BS)
        rk = tl.load(rkbase + s_idx, mask=smask, other=0).to(tl.int64)
        sc = tl.where(smask[None, :], dot << rk[None, :], NEG)
        m = tl.maximum(m, tl.max(sc, axis=1))
    z = tl.maximum(24 - rq, 0)
    e_lim = 40 - rq - z
    lb = tl.full((RP,), lim_base, tl.int64)
    lim = tl.where(e_lim >= 0, lb << tl.maximum(e_lim, 0), _round_shift(lb, tl.maximum(-e_lim, 0)))
    tsh = 50 - rq - z
    one_row = (r_idx == R)[:, None]
    real = rmask[:, None]
    a0 = tl.zeros((RP, D), tl.int32)   # p' lo limb x w limbs 0..3
    a1 = tl.zeros((RP, D), tl.int32)
    a2 = tl.zeros((RP, D), tl.int32)
    a3 = tl.zeros((RP, D), tl.int32)
    b0 = tl.zeros((RP, D), tl.int32)   # p' hi limb x w limbs 0..3
    b1 = tl.zeros((RP, D), tl.int32)
    b2 = tl.zeros((RP, D), tl.int32)
    b3 = tl.zeros((RP, D), tl.int32)
    den = tl.zeros((RP,), tl.int64)
    for s0 in range(0, L, BS):
        s_idx = s0 + tl.arange(0, BS)
        smask = s_idx < L
        kt = tl.load(kbase + s_idx[None, :] * sk_s + d_idx[:, None], mask=smask[None, :], other=0).to(tl.int32)
        kh, kl = _limb_split(kt)
        dot = _qk_limbs(qh, ql, kh.to(tl.int8), kl.to(tl.int8))
        rk = tl.load(rkbase + s_idx, mask=smask, other=0).to(tl.int64)
        sc = dot << rk[None, :]
        delta = _round_shift(sc - m[:, None], z[:, None])
        delta = tl.maximum(delta, -lim[:, None])
        t = _round_shift(delta * cl64, tsh[:, None])
        p = (_exp2_neg(t, T1, T2) + (1 << 14)) >> 15
        p = tl.where(smask[None, :] & real, p, 0)
        den += tl.sum(p, axis=1)
        pp = tl.where(real, p - (1 << 14), tl.where(one_row & smask[None, :], 1, 0)).to(tl.int32)
        ph, pl = _limb_split(pp)
        ph = tl.where(one_row, 0, ph).to(tl.int8)
        pl = tl.where(one_row, pp, pl).to(tl.int8)
        v = tl.load(vbase + s_idx[:, None] * sk_s + d_idx[None, :], mask=smask[:, None], other=0).to(tl.int32)
        rv = tl.load(rvbase + s_idx, mask=smask, other=0).to(tl.int32)
        w = v << rv[:, None]                                                        # (BS, D), |w| < 2^30
        w1, w0 = _limb_split(w)
        w2, w1 = _limb_split(w1)
        w3, w2 = _limb_split(w2)
        w0 = w0.to(tl.int8)
        w1 = w1.to(tl.int8)
        w2 = w2.to(tl.int8)
        w3 = w3.to(tl.int8)
        a0 += tl.dot(pl, w0, out_dtype=tl.int32)
        a1 += tl.dot(pl, w1, out_dtype=tl.int32)
        a2 += tl.dot(pl, w2, out_dtype=tl.int32)
        a3 += tl.dot(pl, w3, out_dtype=tl.int32)
        b0 += tl.dot(ph, w0, out_dtype=tl.int32)
        b1 += tl.dot(ph, w1, out_dtype=tl.int32)
        b2 += tl.dot(ph, w2, out_dtype=tl.int32)
        b3 += tl.dot(ph, w3, out_dtype=tl.int32)
    lo = a0.to(tl.int64) + (a1.to(tl.int64) << 8) + (a2.to(tl.int64) << 16) + (a3.to(tl.int64) << 24)
    hi = b0.to(tl.int64) + (b1.to(tl.int64) << 8) + (b2.to(tl.int64) << 16) + (b3.to(tl.int64) << 24)
    sp = lo + (hi << 8)                                                             # sum p' w (real rows)
    sw = tl.sum(tl.where(one_row, lo, 0), axis=0)                                   # sum w (the ones row)
    num = sp + (sw[None, :] << 14)
    o = _floordiv(2 * num + den[:, None], 2 * den[:, None])
    tl.store(O + b * so_b + h * so_h + r_idx[:, None] * so_r + d_idx[None, :], o, mask=rmask[:, None])


# ---------------------------------------------------------------------------------------------
# activation quantization + limb split (equal to intops.quant_po2 followed by intops._limbs8)

@triton.jit
def _quant_rows_kernel(X, XH, XL, R, K, sx, sl, QMAX: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0)
    m = tl.zeros((BK,), tl.int64)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        x = tl.load(X + row * sx + k, mask=k < K, other=0)
        m = tl.maximum(m, tl.abs(x))
    m = tl.max(m, axis=0)
    # r0 = max(0, bitlen(m) - bitlen(QMAX)) = number of shifts r >= 0 with (m >> r) >= 2^(bitlen(QMAX))
    TOP: tl.constexpr = 1 << 15  # bitlen(32639) = 15
    r = 0
    for s in range(0, 48):
        r += ((m >> s) >= TOP).to(tl.int32)
    r = r.to(tl.int64)
    for _ in range(2):
        rm1 = tl.maximum(r - 1, 0)
        rs = tl.where(r > 0, (m + (tl.full((), 1, tl.int64) << rm1)) >> r, m)
        r = r + (rs > QMAX).to(tl.int64)
    tl.store(R + row, r)
    rm1 = tl.maximum(r - 1, 0)
    bias = tl.where(r > 0, tl.full((), 1, tl.int64) << rm1, 0)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        x = tl.load(X + row * sx + k, mask=k < K, other=0)
        q = (x + bias) >> r
        lo = ((q + 128) & 255) - 128
        hi = (q - lo) >> 8
        tl.store(XH + row * sl + k, hi.to(tl.int8), mask=k < K)
        tl.store(XL + row * sl + k, lo.to(tl.int8), mask=k < K)


def quant_rows(x, Kp=None):
    """x: (N, K) int64 -> (xh, xl) int8 limbs (N, Kp) zero-padded to Kp columns, r (N,) int64."""
    N, K = x.shape
    Kp = Kp or K
    x = x.contiguous()
    xh = torch.zeros((N, Kp), dtype=torch.int8, device=x.device)
    xl = torch.zeros((N, Kp), dtype=torch.int8, device=x.device)
    r = torch.empty(N, dtype=torch.int64, device=x.device)
    _quant_rows_kernel[(N,)](x, xh, xl, r, K, x.stride(0), xh.stride(0), QMAX=I.Q16_MAX, BK=1024, num_warps=4)
    return xh, xl, r


# ---------------------------------------------------------------------------------------------
# int8-limb GEMM with the requantization epilogue (equal to IntLM._linear)

@triton.jit
def _limb_gemm_kernel(XH, XL, WH, WL, R, MC, KE, BIAS, RES, Y, M, N, K, fx_minus_fout,
                      sx, sw, sy, sres, TWO_W: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_RES: tl.constexpr,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    hh = tl.zeros((BM, BN), tl.int32)
    lh = tl.zeros((BM, BN), tl.int32)
    hl = tl.zeros((BM, BN), tl.int32)
    ll = tl.zeros((BM, BN), tl.int32)
    for k0 in range(0, K, BK):
        kk = k0 + rk
        am = (rm[:, None] < M) & (kk[None, :] < K)
        bm = (kk[:, None] < K) & (rn[None, :] < N)
        xh = tl.load(XH + rm[:, None] * sx + kk[None, :], mask=am, other=0)
        xl = tl.load(XL + rm[:, None] * sx + kk[None, :], mask=am, other=0)
        wh = tl.load(WH + rn[None, :] * sw + kk[:, None], mask=bm, other=0)   # (BK, BN) view of (N, K)
        hh += tl.dot(xh, wh, out_dtype=tl.int32)
        lh += tl.dot(xl, wh, out_dtype=tl.int32)
        if TWO_W:
            wl = tl.load(WL + rn[None, :] * sw + kk[:, None], mask=bm, other=0)
            hl += tl.dot(xh, wl, out_dtype=tl.int32)
            ll += tl.dot(xl, wl, out_dtype=tl.int32)
    if TWO_W:
        acc = (hh.to(tl.int64) << 16) + ((lh.to(tl.int64) + hl.to(tl.int64)) << 8) + ll.to(tl.int64)
    else:
        acc = (hh.to(tl.int64) << 8) + lh.to(tl.int64)
    nmask = rn < N
    mmask = rm < M
    mc = tl.load(MC + rn, mask=nmask, other=0)
    ke = tl.load(KE + rn, mask=nmask, other=0)
    r = tl.load(R + rm, mask=mmask, other=0)
    prod = acc * mc[None, :]
    sh = ke[None, :] + (fx_minus_fout - r)[:, None]
    shc = tl.minimum(sh, 62)
    rs = (prod + tl.where(shc > 0, tl.full(shc.shape, 1, tl.int64) << tl.maximum(shc - 1, 0), 0)) >> tl.maximum(shc, 0)
    y = tl.where(sh >= 0, rs, prod << tl.maximum(-sh, 0))
    if HAS_BIAS:
        y += tl.load(BIAS + rn, mask=nmask, other=0)[None, :]
    if HAS_RES:
        y += tl.load(RES + rm[:, None] * sres + rn[None, :], mask=mmask[:, None] & nmask[None, :], other=0)
    tl.store(Y + rm[:, None] * sy + rn[None, :], y, mask=mmask[:, None] & nmask[None, :])


def _gemm_cfg(N, K):
    """Tile config (BM, BN, BK, num_warps, num_stages) by weight shape, from a sweep on an RTX 6000 Ada
    (M = 256). Integer results do not depend on the tiling, so this only changes speed, never bits."""
    if N >= 65536:                     # LM head
        return (64, 128, 128, 8, 2)
    if N >= 3072:                      # fused qkv, gate/up
        return (64, 128, 64, 8, 4)
    return (64, 64, 128, 4, 4)         # o, down, small qkv


def limb_linear(x, Fx, p, F_out, res=None, cfg=None):
    """Fused ``IntLM._qlinear``: x (M, K) int64 at F = Fx -> (M, N) int64 at F_out (+ res, if given)."""
    from .model import F_H
    assert F_out == F_H, "the bias epilogue assumes F_out == F_H"
    W = p["W"]
    N, K = W.shape
    xh, xl, r = quant_rows(x)
    limbs = W.limbs()
    wh = limbs[0][0]
    wl = limbs[1][0] if len(limbs) > 1 else wh
    M = x.shape[0]
    y = torch.empty((M, N), dtype=torch.int64, device=x.device)
    bias = p["b"] if p["b"] is not None else p["m"]
    BM, BN, BK, nw, ns = cfg or _gemm_cfg(N, K)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    if res is not None:
        assert res.shape == (M, N) and res.dtype == torch.int64
    rs = res if res is not None else y
    _limb_gemm_kernel[grid](xh, xl, wh, wl, r, p["m"], p["ke"], bias, rs, y, M, N, K, Fx - F_out,
                            xh.stride(0), wh.stride(0), y.stride(0), rs.stride(0), TWO_W=len(limbs) > 1,
                            HAS_BIAS=p["b"] is not None, HAS_RES=res is not None, BM=BM, BN=BN, BK=BK,
                            num_warps=nw, num_stages=ns)
    return y


# ---------------------------------------------------------------------------------------------
# logits -> frequencies -> CDF (equal to IntLM.freqs followed by cumsum with a leading 0)

@triton.jit
def _freqs_cdf_kernel(LG, CDF, T1, T2, V, sl, sc, l2e, clamp, PREC: tl.constexpr, BV: tl.constexpr):
    row = tl.program_id(0)
    NEG = -(1 << 62)
    # pass 1: max logit and its first index
    best = tl.full((BV,), NEG, tl.int64)
    for v0 in range(0, V, BV):
        v = v0 + tl.arange(0, BV)
        x = tl.load(LG + row * sl + v, mask=v < V, other=NEG)
        best = tl.maximum(best, x)
    mx = tl.max(best, axis=0)
    l2e64 = tl.full((), l2e, tl.int64)
    # pass 2: S = sum e and max e (the remainder goes to the first index of max e, as in IntLM.freqs)
    ssum = tl.zeros((BV,), tl.int64)
    emx = tl.zeros((BV,), tl.int64)
    for v0 in range(0, V, BV):
        v = v0 + tl.arange(0, BV)
        x = tl.load(LG + row * sl + v, mask=v < V, other=mx)
        d = tl.maximum(x - mx, -clamp)
        t = (d * l2e64 + (1 << 29)) >> 30
        e = tl.where(v < V, _exp2_neg(t, T1, T2), 0)
        ssum += e
        emx = tl.maximum(emx, e)
    S = tl.sum(ssum, axis=0)
    emax = tl.max(emx, axis=0)
    TOT: tl.constexpr = (1 << PREC)
    tot = TOT - V
    # pass 3: sum of frequencies -> remainder; first index of max e
    fsum = tl.zeros((BV,), tl.int64)
    first = tl.full((BV,), 1 << 40, tl.int64)
    for v0 in range(0, V, BV):
        v = v0 + tl.arange(0, BV)
        x = tl.load(LG + row * sl + v, mask=v < V, other=mx)
        d = tl.maximum(x - mx, -clamp)
        e = _exp2_neg((d * l2e64 + (1 << 29)) >> 30, T1, T2)
        fsum += tl.where(v < V, 1 + (e * tot) // S, 0)
        first = tl.minimum(first, tl.where((v < V) & (e == emax), v.to(tl.int64), 1 << 40))
    rem = TOT - tl.sum(fsum, axis=0)
    am = tl.min(first, axis=0)
    # pass 4: CDF[v + 1] = sum_{j <= v} f_j (+ rem from the argmax on)
    tl.store(CDF + row * sc, 0)
    carry = tl.zeros((), tl.int64)
    for v0 in range(0, V, BV):
        v = v0 + tl.arange(0, BV)
        x = tl.load(LG + row * sl + v, mask=v < V, other=mx)
        d = tl.maximum(x - mx, -clamp)
        e = _exp2_neg((d * l2e64 + (1 << 29)) >> 30, T1, T2)
        f = tl.where(v < V, 1 + (e * tot) // S, 0) + tl.where(v == am, rem, 0)
        c = tl.cumsum(f, axis=0) + carry
        tl.store(CDF + row * sc + 1 + v, c, mask=v < V)
        carry += tl.sum(f, axis=0)


def freqs_cdf(logits, l2e, clamp, prec):
    """logits (B, V) int64 at F_H -> (B, V+1) int64 CDF; equal to the torch path."""
    B, V = logits.shape
    logits = logits.contiguous()
    cdf = torch.empty((B, V + 1), dtype=torch.int64, device=logits.device)
    t1, t2 = I.exp_tables_on(logits.device)
    _freqs_cdf_kernel[(B,)](logits, cdf, t1, t2, V, logits.stride(0), cdf.stride(0), l2e, clamp,
                            PREC=prec, BV=1024, num_warps=8)
    return cdf


@triton.jit
def _freqs_lookup_kernel(LG, Q, OSYM, OS, OF, T1, T2, V, sl, l2e, clamp,
                         PREC: tl.constexpr, BV: tl.constexpr, NB: tl.constexpr, DECODE: tl.constexpr):
    """One row of ``freqs_cdf`` without writing the CDF: the coder needs one (symbol, start, freq) per
    lane. Encode (DECODE=0): Q is the symbol. Decode: Q is the rANS slot, and the symbol is the one
    whose [start, start + freq) holds it (= searchsorted(cdf, slot, right=True) - 1). Same integer
    frequencies as _freqs_cdf_kernel; the CDF is only summed per BV-block and scanned in one block."""
    row = tl.program_id(0)
    NEG = -(1 << 62)
    best = tl.full((BV,), NEG, tl.int64)
    for v0 in range(0, V, BV):
        v = v0 + tl.arange(0, BV)
        best = tl.maximum(best, tl.load(LG + row * sl + v, mask=v < V, other=NEG))
    mx = tl.max(best, axis=0)
    l2e64 = tl.full((), l2e, tl.int64)
    ssum = tl.zeros((BV,), tl.int64)
    emx = tl.zeros((BV,), tl.int64)
    for v0 in range(0, V, BV):
        v = v0 + tl.arange(0, BV)
        x = tl.load(LG + row * sl + v, mask=v < V, other=mx)
        e = tl.where(v < V, _exp2_neg((tl.maximum(x - mx, -clamp) * l2e64 + (1 << 29)) >> 30, T1, T2), 0)
        ssum += e
        emx = tl.maximum(emx, e)
    S = tl.sum(ssum, axis=0)
    emax = tl.max(emx, axis=0)
    TOT: tl.constexpr = (1 << PREC)
    tot = TOT - V
    # block sums of the frequencies (before the remainder), and the first index of max e
    bidx = tl.arange(0, NB)
    bsum = tl.zeros((NB,), tl.int64)
    first = tl.full((BV,), 1 << 40, tl.int64)
    for v0 in range(0, V, BV):
        v = v0 + tl.arange(0, BV)
        x = tl.load(LG + row * sl + v, mask=v < V, other=mx)
        e = _exp2_neg((tl.maximum(x - mx, -clamp) * l2e64 + (1 << 29)) >> 30, T1, T2)
        f = tl.where(v < V, 1 + (e * tot) // S, 0)
        bsum = tl.where(bidx == v0 // BV, tl.sum(f, axis=0), bsum)
        first = tl.minimum(first, tl.where((v < V) & (e == emax), v.to(tl.int64), 1 << 40))
    am = tl.min(first, axis=0)
    rem = TOT - tl.sum(bsum, axis=0)
    bsum = bsum + tl.where(bidx == am // BV, rem, 0)
    cum = tl.cumsum(bsum, axis=0)                        # inclusive; padded blocks stay at TOT
    q = tl.load(Q + row)
    if DECODE:
        blk = tl.sum((cum <= q).to(tl.int64), axis=0)    # block holding the slot (q < TOT)
    else:
        blk = q // BV
    base = tl.sum(tl.where(bidx == blk, cum - bsum, 0), axis=0)
    v = blk * BV + tl.arange(0, BV)
    x = tl.load(LG + row * sl + v, mask=v < V, other=mx)
    e = _exp2_neg((tl.maximum(x - mx, -clamp) * l2e64 + (1 << 29)) >> 30, T1, T2)
    f = tl.where(v < V, 1 + (e * tot) // S, 0) + tl.where(v == am, rem, 0)
    c = tl.cumsum(f, axis=0) + base                      # c[j] = CDF[v_j + 1]
    if DECODE:
        sym = blk * BV + tl.sum(((c <= q) & (v < V)).to(tl.int64), axis=0)
    else:
        sym = q
    fs = tl.sum(tl.where(v == sym, f, 0), axis=0)
    st = tl.sum(tl.where(v == sym, c, 0), axis=0) - fs
    tl.store(OSYM + row, sym)
    tl.store(OS + row, st)
    tl.store(OF + row, fs)


def freqs_lookup(logits, q, l2e, clamp, prec, decode):
    """logits (B, V) int64, q (B,) int64 (symbols, or rANS slots if decode) -> (sym, start, freq), each
    (B,) int64, equal to reading the CDF of ``freqs_cdf`` (gather, or searchsorted for decode)."""
    B, V = logits.shape
    logits = logits.contiguous()
    BV = 1024
    out = torch.empty((3, B), dtype=torch.int64, device=logits.device)
    t1, t2 = I.exp_tables_on(logits.device)
    _freqs_lookup_kernel[(B,)](logits, q.contiguous(), out[0], out[1], out[2], t1, t2, V, logits.stride(0),
                               l2e, clamp, PREC=prec, BV=BV, NB=triton.next_power_of_2(triton.cdiv(V, BV)),
                               DECODE=bool(decode), num_warps=8)
    return out[0], out[1], out[2]


# ---------------------------------------------------------------------------------------------
# fused elementwise kernels for the decode step (each equal to its IntLM / intops reference)

@triton.jit
def _po2_shift(m, QMAX: tl.constexpr):
    """intops.quant_po2's shift for a non-negative max m (scalar int64)."""
    TOP: tl.constexpr = 1 << 15  # 2^bitlen(Q16_MAX)
    r = 0
    for s in range(0, 48):
        r += ((m >> s) >= TOP).to(tl.int32)
    r = r.to(tl.int64)
    for _ in range(2):
        rs = tl.where(r > 0, (m + (tl.full((), 1, tl.int64) << tl.maximum(r - 1, 0))) >> r, m)
        r = r + (rs > QMAX).to(tl.int64)
    return r


@triton.jit
def _rshift_round(x, r):
    """round(x / 2^r) for a scalar 0 <= r <= 62 (int64)."""
    bias = tl.where(r > 0, tl.full((), 1, tl.int64) << tl.maximum(r - 1, 0), 0)
    return (x + bias) >> r


@triton.jit
def _isqrt(n):
    s = tl.sqrt(n.to(tl.float64)).to(tl.int64)
    for _ in range(2):
        s = s - (s * s > n).to(tl.int64)
        s = s + ((s + 1) * (s + 1) <= n).to(tl.int64)
    return s


@triton.jit
def _rmsnorm_kernel(X, G, Y, D, sx, sy, eps60, fshift, QMAX: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    mx = tl.zeros((BD,), tl.int64)
    for d0 in range(0, D, BD):
        d = d0 + tl.arange(0, BD)
        mx = tl.maximum(mx, tl.abs(tl.load(X + row * sx + d, mask=d < D, other=0)))
    r = _po2_shift(tl.max(mx, axis=0), QMAX)
    ss = tl.zeros((BD,), tl.int64)
    for d0 in range(0, D, BD):
        d = d0 + tl.arange(0, BD)
        hs = _rshift_round(tl.load(X + row * sx + d, mask=d < D, other=0), r)
        ss += hs * hs
    es = tl.minimum(20 + 2 * r, 62)                       # 60 - 2 (F_H - r), F_H = 20
    eps = (tl.full((), eps60, tl.int64) + (tl.full((), 1, tl.int64) << (es - 1))) >> es
    N = ((tl.sum(ss, axis=0) + D * eps) << 20) // D       # << 2 G_NORM; non-negative, so // floors
    den = tl.maximum(_isqrt(N), 1)
    for d0 in range(0, D, BD):
        d = d0 + tl.arange(0, BD)
        hs = _rshift_round(tl.load(X + row * sx + d, mask=d < D, other=0), r)
        g = tl.load(G + d, mask=d < D, other=0)
        a = (hs * g) << fshift
        tl.store(Y + row * sy + d, _floordiv(2 * a + den, 2 * den), mask=d < D)


def rmsnorm(x, gq_Fg, eps60):
    """Equal to ``IntLM._rmsnorm`` (G_NORM = 10, F_H = 20)."""
    from .model import F_H, G_NORM
    gq, Fg = gq_Fg
    fshift = G_NORM + F_H - Fg
    assert fshift >= 0 and F_H == 20 and G_NORM == 10
    M, D = x.shape
    x = x.contiguous()
    y = torch.empty_like(x)
    _rmsnorm_kernel[(M,)](x, gq, y, D, x.stride(0), y.stride(0), eps60, fshift, QMAX=I.Q16_MAX, BD=1024,
                          num_warps=8)
    return y


@triton.jit
def _rope_quant_kernel(X, COS, SIN, POS, QQ, RQ, KQ, RK, VQ, RV, FLAG,
                       H, KVH, sx, sc_pos, sq_b, sk_b, sk_h, sk_s, sr_b, sr_h,
                       HALF: tl.constexpr, KV_MAX: tl.constexpr, QMAX: tl.constexpr):
    b = tl.program_id(0)
    j = tl.program_id(1)                     # head index in the fused qkv row: q heads, k heads, v heads
    i = tl.arange(0, HALF)
    base = X + b * sx + j * (2 * HALF)
    x1 = tl.load(base + i)
    x2 = tl.load(base + HALF + i)
    pos = tl.load(POS)
    c = tl.load(COS + pos * sc_pos + i)
    s = tl.load(SIN + pos * sc_pos + i)
    rot = j < H + KVH
    y1 = tl.where(rot, (x1 * c - x2 * s + (1 << 29)) >> 30, x1)
    y2 = tl.where(rot, (x2 * c + x1 * s + (1 << 29)) >> 30, x2)
    r = _po2_shift(tl.maximum(tl.max(tl.abs(y1), axis=0), tl.max(tl.abs(y2), axis=0)), QMAX)
    q1 = _rshift_round(y1, r)
    q2 = _rshift_round(y2, r)
    if j < H:
        tl.store(QQ + b * sq_b + j * (2 * HALF) + i, q1)
        tl.store(QQ + b * sq_b + j * (2 * HALF) + HALF + i, q2)
        tl.store(RQ + b * H + j, r)
    else:
        tl.atomic_max(FLAG, (r > KV_MAX).to(tl.int32))
        if j < H + KVH:
            h = j - H
            kb = KQ + b * sk_b + h * sk_h + pos * sk_s
            tl.store(kb + i, q1.to(tl.int16))
            tl.store(kb + HALF + i, q2.to(tl.int16))
            tl.store(RK + b * sr_b + h * sr_h + pos, r.to(tl.int8))
        else:
            h = j - H - KVH
            vb = VQ + b * sk_b + h * sk_h + pos * sk_s
            tl.store(vb + i, q1.to(tl.int16))
            tl.store(vb + HALF + i, q2.to(tl.int16))
            tl.store(RV + b * sr_b + h * sr_h + pos, r.to(tl.int8))


def rope_quant_cache(qkv, cos, sin, pos, cache, H, KVH, d, flag):
    """Fused decode-step RoPE + quantization + cache write. qkv: (B, (H + 2 KVH) d) int64 at F_H.
    Writes kq/rk/vq/rv at ``pos`` and returns (qq (B, H, d), rq (B, H, 1)), equal to the reference
    (_rope, kv_quant, index_copy_, quant_po2 of q)."""
    from .model import KV_SHIFT_MAX
    B = qkv.shape[0]
    qkv = qkv.contiguous()
    kq, rk, vq, rv = cache["kq"], cache["rk"], cache["vq"], cache["rv"]
    assert kq.is_contiguous() and rk.is_contiguous() and cos.is_contiguous()
    qq = torch.empty((B, H, d), dtype=torch.int64, device=qkv.device)
    rq = torch.empty((B, H, 1), dtype=torch.int64, device=qkv.device)
    _rope_quant_kernel[(B, H + 2 * KVH)](
        qkv, cos, sin, pos, qq, rq, kq, rk, vq, rv, flag, H, KVH, qkv.stride(0), cos.stride(0),
        qq.stride(0), kq.stride(0), kq.stride(1), kq.stride(2), rk.stride(0), rk.stride(1),
        HALF=d // 2, KV_MAX=KV_SHIFT_MAX, QMAX=I.Q16_MAX, num_warps=1)
    return qq, rq


@triton.jit
def _silu_mul_kernel(GU, Y, T1, T2, N, I_, sgu, sy, l2e, BN: tl.constexpr):
    row = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    msk = n < I_
    g = tl.load(GU + row * sgu + n, mask=msk, other=0)
    u = tl.load(GU + row * sgu + I_ + n, mask=msk, other=0)
    a = tl.minimum(tl.abs(g), 32 << 20)
    t = -((a * tl.full((), l2e, tl.int64) + (1 << 29)) >> 30)
    e = _exp2_neg(t, T1, T2)
    one = tl.full((), 1 << 30, tl.int64)
    den = one + e
    num = tl.where(g >= 0, tl.full((), 1 << 60, tl.int64), e << 30)
    sig = (2 * num + den) // (2 * den)                   # positive: // floors
    sv = (g * sig + (1 << 29)) >> 30
    out = (((sv + 128) >> 8) * ((u + 128) >> 8) + 8) >> 4   # F_H - 16 = 4
    tl.store(Y + row * sy + n, out, mask=msk)


def silu_mul(gu, inter, l2e):
    """gu: (M, 2 I) int64 (gate then up). Equal to ``IntLM._silu_mul(g, u)``."""
    from .model import F_H
    assert F_H == 20
    M = gu.shape[0]
    gu = gu.contiguous()
    y = torch.empty((M, inter), dtype=torch.int64, device=gu.device)
    t1, t2 = I.exp_tables_on(gu.device)
    BN = 1024
    _silu_mul_kernel[(M, triton.cdiv(inter, BN))](gu, y, t1, t2, M, inter, gu.stride(0), y.stride(0), l2e,
                                                 BN=BN, num_warps=4)
    return y
