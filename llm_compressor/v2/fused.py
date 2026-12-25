"""Fused, deterministic logits -> rANS lookup kernel (Triton).

Replaces softmax -> float64 scale -> floor -> cumsum -> gather/searchsorted, without materializing the
(B, V+1) int64 CDF. One program per lane, looping over the vocabulary in fixed-size blocks:

  pass 1  max and argmax (first occurrence)
  pass 2  sum of exp(x - max)                             (fp32, fixed block order: deterministic)
  pass 3  total of f_i = floor(exp(x_i - max) / sum * (M - V)) + 1  ->  remainder r = M - total
  pass 4  both lookups at once, with the remainder r added to the argmax symbol:
          (a) target lookup:  start = sum_{i<tgt} f_i,  freq = f_tgt
          (b) slot search:    the sym with cdf[sym] <= slot < cdf[sym + 1], and its start and freq

Encode and decode call **the same compiled kernel** (encode uses (a), decode uses (b)), so their
frequency tables match by construction. Two differently compiled kernels could compute fp32 math
differently. The frequencies differ slightly from `rans.logits_to_cdf` (different exp and rounding),
so the "triton" CDF mode has its own fingerprint family, which includes the Triton version (a
compiler upgrade may change the generated fp32 code). FMA contraction is disabled explicitly.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_lookup_kernel(logits_ptr, stride, V, M, K,
                         tgt_ptr, slot_ptr,
                         t_start_ptr, t_freq_ptr, sym_ptr, s_start_ptr, s_freq_ptr, total_ptr,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = logits_ptr + pid * stride
    offs0 = tl.arange(0, BLOCK)

    # pass 1: max, argmax (first occurrence)
    m = tl.full((), float("-inf"), tl.float32)
    am = tl.full((), 0, tl.int64)
    for start in range(0, V, BLOCK):
        offs = start + offs0
        x = tl.load(row + offs, mask=offs < V, other=float("-inf")).to(tl.float32)
        bm = tl.max(x, axis=0)
        bi = tl.min(tl.where(x == bm, offs, V), axis=0).to(tl.int64)
        upd = bm > m
        am = tl.where(upd, bi, am)
        m = tl.maximum(m, bm)

    # pass 2: sum exp
    s = tl.full((), 0.0, tl.float32)
    for start in range(0, V, BLOCK):
        offs = start + offs0
        x = tl.load(row + offs, mask=offs < V, other=float("-inf")).to(tl.float32)
        s += tl.sum(tl.exp(x - m), axis=0)

    # pass 3: integer total -> remainder
    tot = tl.full((), 0, tl.int64)
    for start in range(0, V, BLOCK):
        offs = start + offs0
        valid = offs < V
        x = tl.load(row + offs, mask=valid, other=float("-inf")).to(tl.float32)
        f = tl.floor(tl.exp(x - m) / s * K).to(tl.int64) + 1
        tot += tl.sum(tl.where(valid, f, 0), axis=0)
    r = M - tot

    # pass 4: target lookup and slot search
    tgt = tl.load(tgt_ptr + pid)
    slot = tl.load(slot_ptr + pid)
    c = tl.full((), 0, tl.int64)          # running prefix (exclusive) before this block
    t_start = tl.full((), 0, tl.int64)
    t_freq = tl.full((), 0, tl.int64)
    sym = tl.full((), -1, tl.int64)
    s_start = tl.full((), 0, tl.int64)
    s_freq = tl.full((), 0, tl.int64)
    for start in range(0, V, BLOCK):
        offs = start + offs0
        valid = offs < V
        x = tl.load(row + offs, mask=valid, other=float("-inf")).to(tl.float32)
        f = tl.floor(tl.exp(x - m) / s * K).to(tl.int64) + 1
        f = tl.where(offs == am, f + r, f)
        f = tl.where(valid, f, 0)
        incl = tl.cumsum(f, axis=0) + c          # inclusive prefix
        excl = incl - f
        # (a) target
        is_t = offs == tgt
        t_start += tl.sum(tl.where(is_t, excl, 0), axis=0)
        t_freq += tl.sum(tl.where(is_t, f, 0), axis=0)
        # (b) slot: the first index with incl > slot (if not found in an earlier block)
        hit = valid & (incl > slot) & (excl <= slot)
        found = tl.sum(hit.to(tl.int64), axis=0) > 0
        idx = tl.min(tl.where(hit, offs, V), axis=0).to(tl.int64)
        take = found & (sym < 0)
        is_i = offs == idx
        sym = tl.where(take, idx, sym)
        s_start = tl.where(take, tl.sum(tl.where(is_i, excl, 0), axis=0), s_start)
        s_freq = tl.where(take, tl.sum(tl.where(is_i, f, 0), axis=0), s_freq)
        c += tl.sum(f, axis=0)

    tl.store(t_start_ptr + pid, t_start)
    tl.store(t_freq_ptr + pid, t_freq)
    tl.store(sym_ptr + pid, sym)
    tl.store(s_start_ptr + pid, s_start)
    tl.store(s_freq_ptr + pid, s_freq)
    tl.store(total_ptr + pid, c)  # must equal M; checked by the engine once per wave


class FusedLookup:
    """Preallocated outputs so the call can be captured in a CUDA graph."""

    def __init__(self, B, device, prec, block=2048, num_warps=8):
        self.prec, self.block, self.num_warps = prec, block, num_warps
        z = lambda: torch.zeros(B, dtype=torch.int64, device=device)  # noqa: E731
        self.t_start, self.t_freq, self.sym, self.s_start, self.s_freq = z(), z(), z(), z(), z()
        self.total = z()

    def __call__(self, logits, tgt, slot):
        B, V = logits.shape
        M = 1 << self.prec
        logits = logits.contiguous()
        _fused_lookup_kernel[(B,)](
            logits, logits.stride(0), V, M, float(M - V), tgt, slot,
            self.t_start, self.t_freq, self.sym, self.s_start, self.s_freq, self.total,
            BLOCK=self.block, num_warps=self.num_warps,
            enable_fp_fusion=False)  # explicit: Triton's default changes in 3.10 and would alter the tables
        return self.t_start, self.t_freq, self.sym, self.s_start, self.s_freq, self.total
