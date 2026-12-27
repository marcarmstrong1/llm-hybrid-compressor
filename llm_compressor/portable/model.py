"""Portable integer transformer (spec "hzint-0"): Llama and Qwen2 families.

Every value is an integer and every operation is exact, so the output (next-token frequency tables
for rANS) is identical on every CPU and GPU. The model is *defined* by this file, the exp2/RoPE
tables (generated with mpmath and hashed) and the bf16 checkpoint, which is converted to integers
exactly from its bits. Nothing depends on floating-point rounding, except fp64 matmuls whose operands
and partial sums are integers below 2^53 (exact by construction).

Number formats (F = fractional bits):
- residual stream, q/k/v/gate/up/logits: int64, F_H = 20
- GEMM inputs: 16-bit integers with a per-token power-of-two shift (``intops.quant_po2``)
- weights: W bits per output row, with an integer row scale (m_c, e_c)
- K/V cache: 16-bit with a per-(token, kv-head) power-of-two shift (same bytes as bf16)
- softmax / CDF: log2-domain fixed point (F 20) and table exp2 in Q.30; attention weights Q.15
"""
import hashlib
import math

import torch

from . import intops as I

F_H = 20
G_NORM = 10
PROB_BITS = 15          # attention probabilities: Q.15, so p * v fits in 31 bits
KV_SHIFT_MAX = 15       # K/V cache shifts; larger means |value| > 2^(KV_SHIFT_MAX + 15 - F_H) = 1024
SPEC = "hzint-1"
ROPE_HASH_ROWS = 256


def _fp64_mm_limbs(p, w, bits=16):
    """Exact sum_j p[.., j] * w[.., j, :] for |p| <= 2^15, |w| < 2^31, S <= 2^11 keys: split w into a
    signed high limb and an unsigned 16-bit low limb so each fp64 matmul stays below 2^53."""
    lo = w & ((1 << bits) - 1)
    hi = w >> bits
    return (I.fp64_bmm(p, hi, 15 + 15 + 12) << bits) + I.fp64_bmm(p, lo, 15 + 16 + 12)


def attend(qq, rq, kq, rk, vq, rv, mask, cl, lim_base):
    """Exact attention for one block of queries against a K/V cache.

    qq, rq: (B, H, T, d), (B, H, T, 1)  query = qq * 2^(rq - F_H)
    kq, rk: (B, H, S, d), (B, H, S, 1)  key   = kq * 2^(rk - F_H)   (kv heads already repeated)
    vq, rv: same for values. mask: (T, S) bool or None (all visible).
    Returns (B, H, T, d) int64 at F_H."""
    dot = I.fp64_bmm(qq, kq.transpose(-1, -2), 30 + 8)          # |dot| <= 2^30 * d
    sc = dot << rk.transpose(-1, -2)                             # value sc * 2^(rq - 2 F_H)
    if mask is not None:
        sc = sc.masked_fill(~mask, -(1 << 62))
    delta = sc - sc.amax(-1, keepdim=True)
    z = (24 - rq).clamp(min=0)                                   # keeps |delta * cl| < 2^52
    delta = I.round_shift(delta, z)
    lim = I.round_shift(torch.full_like(rq, lim_base), -(2 * F_H - rq - z))
    delta = torch.maximum(delta, -lim)                           # natural units >= -24
    t = I.round_shift(delta * cl, 30 + 2 * F_H - rq - z - 20)    # log2 domain, F 20
    p = I.round_shift(I.exp2_neg(t), 30 - PROB_BITS)
    if mask is not None:
        p = p.masked_fill(~mask, 0)
    w = vq << rv                                                 # value at F_H; |w| < 2^31 asserted by caller
    num = _fp64_mm_limbs(p, w)
    return I.div_round(num, p.sum(-1, keepdim=True))


# ---------------------------------------------------------------------------------------------
# exact conversion from the checkpoint's floats

def resolve_revision(model_id):
    """The Hub commit of the cached checkpoint (transformers 5 no longer records it in the config):
    its snapshot directory name. A local directory gives "local"; anything else "?"."""
    import os
    from pathlib import Path
    if os.path.isdir(model_id):
        return "local"
    try:
        from huggingface_hub import hf_hub_download
        p = Path(hf_hub_download(model_id, "config.json"))
        if p.parent.parent.name == "snapshots":
            return p.parent.name
    except Exception:
        pass
    return "?"


def kernel_level(device):
    """Which Triton integer kernels a device runs (every level gives the same bits):

    2: all of them, including the int8 tensor-core GEMM and attention (compute capability 8.0+);
    1: the kernels without int8 ``tl.dot`` (rmsnorm, RoPE + cache write, SiLU, CUDA-core attention,
       the frequency table), with torch ``_int_mm`` limb GEMMs; the step is still one CUDA graph (7.5+);
    0: the plain torch integer path (CPU, or no Triton)."""
    device = torch.device(device)
    if device.type != "cuda":
        return 0
    try:
        import triton  # noqa: F401
    except ImportError:
        return 0
    cap = torch.cuda.get_device_capability(device)
    return 2 if cap >= (8, 0) else 1 if cap >= (7, 5) else 0


def kernels_supported(device):
    """True if the full fused kernel set (level 2) runs on ``device``."""
    return kernel_level(device) == 2


def _merge(ly, names, wbits):
    """Concatenate linears along the output axis (each output column is independent, so the merged
    GEMM equals the separate ones) and turn the parts into views of the merged weight."""
    parts = [ly[n] for n in names]
    W = I.IntWeight(torch.cat([p["W"]._compact() for p in parts]), wbits)
    bs = [p["b"] for p in parts]
    merged = {"W": W, "m": torch.cat([p["m"] for p in parts]), "ke": torch.cat([p["ke"] for p in parts]),
              "b": torch.cat(bs) if bs[0] is not None else None}
    o = 0
    for n, p in zip(names, parts):
        k = p["W"].shape[0]
        p["W"] = I.IntWeight.view(W, o, k)
        o += k
    return merged


def _mant_exp(t):
    """Exact decomposition of a float tensor: value = m * 2^e with int64 m (|m| <= 2^53)."""
    m, e = torch.frexp(t.detach().cpu().double())
    return (m * (1 << 53)).long(), e.long() - 53


def to_fixed(t, F):
    """round(t * 2^F) exactly (round half up), as int64."""
    m, e = _mant_exp(t)
    return I.round_shift(m, -(e + F))


def quant_rows(w, bits):
    """Per-output-row symmetric quantization, exact from the float bits.

    Returns (wq, m_c, k_minus_e): value(w) ~= wq * m_c * 2^-(k_minus_e), with wq = round(qmax * w / M)
    (M the row max) and m_c = round(M_mant * 2^k / qmax) a ~16-bit integer."""
    qmax = 127 if bits <= 8 else I.Q16_MAX
    m, e = _mant_exp(w)
    # bf16 has 8 significant bits: drop the trailing zeros so products stay small
    assert w.dtype == torch.bfloat16, "portable model expects a bf16 checkpoint"
    m, e = m >> 45, e + 45
    a = m.abs()
    # row max as (mM, eM): compare exact values a * 2^e
    # a * 2^e is exactly representable in fp64 (8-bit mantissa), so this argmax is exact; tied
    # entries have the same value and the same normalized (mantissa, exponent), so any index works.
    idx = (a.double() * torch.pow(2.0, e.double())).argmax(dim=1, keepdim=True)
    mM, eM = a.gather(1, idx).clamp(min=1), e.gather(1, idx)
    d = (eM - e).clamp(min=0, max=40)  # >= 0 since |w| <= M
    wq = I.div_round(qmax * m, mM << d)
    assert wq.abs().max() <= qmax
    k = 23 if bits > 8 else 15
    m_c = I.div_round(mM << k, torch.full_like(mM, qmax)).squeeze(1)
    return wq, m_c, (k - eM.squeeze(1))


# ---------------------------------------------------------------------------------------------
# frozen tables

def rope_tables(cfg, head_dim, max_pos):
    """cos/sin(pos * inv_freq_i) in Q.30, computed with mpmath (exact rounding), shape (max_pos, d/2)."""
    import mpmath
    mpmath.mp.prec = 120
    rp = getattr(cfg, "rope_parameters", None) or {"rope_theta": cfg.rope_theta,
                                                    **(getattr(cfg, "rope_scaling", None) or {})}
    base = mpmath.mpf(rp["rope_theta"])
    half = head_dim // 2
    inv = [1 / base ** (mpmath.mpf(2 * i) / head_dim) for i in range(half)]
    rtype = rp.get("rope_type", "default")
    if rtype == "llama3":
        factor = mpmath.mpf(rp["factor"])
        lo, hi = mpmath.mpf(rp["low_freq_factor"]), mpmath.mpf(rp["high_freq_factor"])
        old = mpmath.mpf(rp["original_max_position_embeddings"])
        lo_wl, hi_wl = old / lo, old / hi
        out = []
        for f in inv:
            wl = 2 * mpmath.pi / f
            if wl < hi_wl:
                out.append(f)
            elif wl > lo_wl:
                out.append(f / factor)
            else:
                s = (old / wl - lo) / (hi - lo)
                out.append((1 - s) * f / factor + s * f)
        inv = out
    elif rtype != "default":
        raise NotImplementedError(f"rope_type {rtype}")
    one = 1 << 30
    cos = [[int(mpmath.nint(mpmath.cos(p * f) * one)) for f in inv] for p in range(max_pos)]
    sin = [[int(mpmath.nint(mpmath.sin(p * f) * one)) for f in inv] for p in range(max_pos)]
    return torch.tensor(cos), torch.tensor(sin)


def mp_const(x_fn, scale_bits):
    import mpmath
    mpmath.mp.prec = 200
    return int(mpmath.nint(x_fn(mpmath) * (1 << scale_bits)))


# ---------------------------------------------------------------------------------------------
# derived integer tensors, and their on-disk cache

_LAYER_LINEARS = (("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"),
                  ("o", "self_attn.o_proj"), ("gate", "mlp.gate_proj"), ("up", "mlp.up_proj"),
                  ("down", "mlp.down_proj"))
CACHE_FORMAT = 1


def _derive(model_id, cfg, wbits, rope_rows):
    """Every integer tensor the model needs, computed exactly from the bf16 checkpoint (slow: ~30 s
    for a 1B model, mostly quant_rows). Names: <linear>.wq/.m/.ke/.b, <norm>.g/.Fg, emb, rope.cos/sin."""
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cpu")
    sd = dict(hf.state_dict())
    del hf
    D = {}

    def lin(key, name, bias=False):
        wq, m_c, ke = quant_rows(sd[name + ".weight"], wbits)
        D[key + ".wq"] = wq.to(torch.int8 if wbits <= 8 else torch.int16)
        D[key + ".m"], D[key + ".ke"] = m_c, ke
        if bias and (name + ".bias") in sd:
            D[key + ".b"] = to_fixed(sd[name + ".bias"], F_H)

    def norm(name):
        g = sd[name + ".weight"]
        _, ex = torch.frexp(g.double().abs().max())        # max < 2^ex, exactly
        Fg = 14 - int(ex)                                  # so |g_q| < 2^14
        D[name + ".g"], D[name + ".Fg"] = to_fixed(g, Fg), torch.tensor(Fg)

    emb = to_fixed(sd["model.embed_tokens.weight"], F_H)
    if emb.abs().max() < (1 << 31):    # int32 holds it exactly (half the memory); gathers widen to int64
        emb = emb.to(torch.int32)
    D["emb"] = emb
    tied = "lm_head.weight" not in sd or cfg.tie_word_embeddings
    lin("head", "model.embed_tokens" if tied else "lm_head")
    qkv_bias = cfg.model_type == "qwen2"
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        norm(p + "input_layernorm")
        norm(p + "post_attention_layernorm")
        for _, n in _LAYER_LINEARS:
            lin(p + n, p + n, qkv_bias and n.startswith("self_attn.") and not n.endswith("o_proj"))
    norm("model.norm")
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    D["rope.cos"], D["rope.sin"] = rope_tables(cfg, d, rope_rows)
    return {k: v.contiguous() for k, v in D.items()}


def _derivation_hash():
    """Hash of the code that computes the derived tensors: any change to it invalidates the cache."""
    import inspect
    src = "".join(inspect.getsource(f) for f in (_derive, quant_rows, to_fixed, _mant_exp, rope_tables,
                                                 I.div_round, I.round_shift))
    return hashlib.sha256(f"{CACHE_FORMAT}|{SPEC}|{F_H}|{src}".encode()).hexdigest()[:16]


def cache_dir():
    import os
    from pathlib import Path
    if os.environ.get("HZIP_CACHE_DIR"):
        return Path(os.environ["HZIP_CACHE_DIR"])
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "hzip"


def _digest(D):
    """sha256 over the names, dtypes, shapes and bytes of every tensor (hashed in parallel)."""
    from concurrent.futures import ThreadPoolExecutor
    names = sorted(D)

    def one(k):
        t = D[k]
        h = hashlib.sha256(f"{k}|{t.dtype}|{tuple(t.shape)}".encode())
        h.update(t.reshape(-1).contiguous().view(torch.uint8).numpy().data if t.numel() else b"")
        return h.digest()
    with ThreadPoolExecutor(8) as ex:
        parts = list(ex.map(one, names))
    return hashlib.sha256(b"".join(parts)).hexdigest()


def derived_tensors(model_id, cfg, wbits, revision, rope_rows):
    """_derive(), through a cache in cache_dir() (HZIP_NO_CACHE=1 disables it). Entries are keyed by
    model, Hub revision, weight bits and the derivation code, and carry a sha256 of their contents
    that is checked on every load: a corrupt cache would make archives other machines cannot decode,
    so on any mismatch the tensors are derived again. Only snapshots with a known revision are cached."""
    import os
    import sys
    use = os.environ.get("HZIP_NO_CACHE") != "1" and revision not in ("?", "local")
    if not use:
        return _derive(model_id, cfg, wbits, rope_rows)
    from safetensors.torch import load_file, save_file
    key = hashlib.sha256(f"{model_id}|{revision}|w{wbits}|{_derivation_hash()}".encode()).hexdigest()[:20]
    path = cache_dir() / f"{model_id.replace('/', '--')}-w{wbits}-{key}.safetensors"
    D = None
    if path.exists():
        try:
            from safetensors import safe_open
            with safe_open(str(path), "pt") as f:
                meta = f.metadata() or {}
            D = load_file(str(path))
            if meta.get("sha256") != _digest(D) or int(D["rope.cos"].shape[0]) < rope_rows:
                D = None     # corrupt, or RoPE rows too short for this max_pos: derive again
        except Exception:
            D = None
        if D is None:
            print(f"hzip: rebuilding the cached integer model {path.name}", file=sys.stderr)
    if D is None:
        D = _derive(model_id, cfg, wbits, max(rope_rows, 4096))   # spare rows: longer max_pos reuses it
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".tmp{os.getpid()}")
            save_file(D, str(tmp), metadata={"sha256": _digest(D), "model": model_id, "revision": revision,
                                             "spec": f"{SPEC}-w{wbits}"})
            os.replace(tmp, path)   # atomic: a reader never sees a partial file
        except OSError as e:     # read-only home, full disk: work without the cache
            print(f"hzip: could not write the model cache ({e}); continuing without it", file=sys.stderr)
    # rows are independent (row p = cos/sin(p * f)), so a longer cached table slices exactly
    D["rope.cos"], D["rope.sin"] = D["rope.cos"][:rope_rows], D["rope.sin"][:rope_rows]
    return D


# ---------------------------------------------------------------------------------------------
# the model

class IntLM:
    def __init__(self, model_id, wbits=16, device="cpu", backend=None, max_pos=2048, check=False):
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(model_id)
        self.cfg, self.model_id, self.wbits, self.check = cfg, model_id, wbits, check
        self.device = torch.device(device)
        self.backend = backend or ("limb" if self.device.type == "cuda" else "fp64")
        fam = cfg.model_type
        assert fam in ("llama", "qwen2"), f"unsupported family {fam}"
        self.H = cfg.num_attention_heads
        self.KVH = cfg.num_key_value_heads
        self.d = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H
        self.L = cfg.num_hidden_layers
        self.revision = resolve_revision(model_id)
        dev = self.device
        D = derived_tensors(model_id, cfg, wbits, self.revision, max(max_pos, ROPE_HASH_ROWS))

        def lin(name):
            W = I.IntWeight(D[name + ".wq"], wbits).to(dev)
            b = D.get(name + ".b")
            return {"W": W, "m": D[name + ".m"].to(dev), "ke": D[name + ".ke"].to(dev),
                    "b": None if b is None else b.to(dev)}

        def norm(name):
            return D[name + ".g"].to(dev), int(D[name + ".Fg"])

        self.emb = D["emb"].to(dev)
        self.head = lin("head")
        self.layers = []
        for i in range(self.L):
            p = f"model.layers.{i}."
            self.layers.append({
                "in_norm": norm(p + "input_layernorm"), "post_norm": norm(p + "post_attention_layernorm"),
                **{k: lin(p + n) for k, n in _LAYER_LINEARS},
            })
        self.final_norm = norm("model.norm")
        for ly in self.layers:  # merged weights for the fused decode path; the parts become views
            ly["qkv"] = _merge(ly, ("q", "k", "v"), wbits)
            ly["gu"] = _merge(ly, ("gate", "up"), wbits)
        cos, sin = D["rope.cos"], D["rope.sin"]
        del D
        # the first ROPE_HASH_ROWS rows identify the RoPE formula and scaling (independent of max_pos)
        self.rope_hash = hashlib.sha256(repr((cos[:ROPE_HASH_ROWS].tolist(),
                                              sin[:ROPE_HASH_ROWS].tolist())).encode()).hexdigest()[:16]
        self.cos, self.sin = cos.to(dev), sin.to(dev)
        self.eps60 = mp_const(lambda mp: mp.mpf(cfg.rms_norm_eps), 60)
        self.cl = mp_const(lambda mp: mp.log(mp.e, 2) / mp.sqrt(self.d), 30)       # log2(e)/sqrt(d), Q.30
        self.l2e = I.log2e_q30()
        self.kv_flag = torch.zeros((), dtype=torch.int32, device=self.device)
        self.attn_lim_base = I.ceil_sqrt_int(576 * self.d)  # ceil(24 sqrt(d)): natural-units clamp of 24
        self.V = cfg.vocab_size
        self.spec = f"{SPEC}-w{wbits}"
        self.set_kernel_level(kernel_level(self.device))

    def set_kernel_level(self, level):
        """use_kernels: int8 tensor-core kernels (level 2); use_triton: the other fused kernels (>= 1)."""
        self.kernel_level = level
        self.use_kernels = level >= 2
        self.use_triton = level >= 1

    # --- building blocks ---------------------------------------------------------------------

    def _linear(self, x, Fx_minus_r, p, F_out=F_H):
        """x: (N, K) int with |x| <= Q16_MAX and value = x * 2^-(Fx_minus_r) (per row, (N,1))."""
        acc = I.imatmul(x, p["W"], self.backend, check=self.check)
        prod = acc * p["m"]
        if self.check:
            assert prod.abs().max() < (1 << 62)
        sh = p["ke"][None, :] + Fx_minus_r - F_out
        y = I.round_shift(prod, sh)
        if p["b"] is not None:
            y = y + I.round_shift(p["b"], F_H - F_out)[None, :]
        return y

    def _qlinear(self, x_fixed, Fx, p):
        """Quantize a fixed-point activation (F = Fx) per row to 16 bits, then apply the linear."""
        if self.use_kernels and x_fixed.is_cuda and not self.check:
            from .kernels import limb_linear
            return limb_linear(x_fixed, Fx, p, F_H)
        q, r = I.quant_po2(x_fixed)
        return self._linear(q, Fx - r, p)

    def _rmsnorm(self, h, gq_Fg):
        gq, Fg = gq_Fg
        hs, rr = I.quant_po2(h)
        D = h.shape[-1]
        ss = (hs * hs).sum(-1, keepdim=True)
        eps = I.round_shift(torch.full_like(rr, self.eps60), 60 - 2 * (F_H - rr))
        N = torch.div((ss + D * eps) << (2 * G_NORM), D, rounding_mode="floor")
        if self.check:
            assert N.max() < (1 << 62)
        den = I.isqrt(N).clamp(min=1)
        return I.div_round((hs * gq) << (G_NORM + F_H - Fg), den)

    def _silu_mul(self, g, u):
        a = g.abs().clamp(max=32 << F_H)
        t = -I.round_shift(a * self.l2e, 30)                       # log2 domain, F 20 (F_H = 20)
        e = I.exp2_neg(t)                                          # Q.30
        one = 1 << 30
        sig = torch.where(g >= 0, I.div_round(torch.full_like(e, 1 << 60), one + e), I.div_round(e << 30, one + e))
        s = I.round_shift(g * sig, 30)                             # F_H
        return I.round_shift(I.round_shift(s, 8) * I.round_shift(u, 8), F_H - 16)

    def _rope(self, x, pos):
        """x: (B, T, heads, d) at F_H; rotate-half convention (HF Llama/Qwen2)."""
        h = self.d // 2
        c, s = self.cos[pos][None, :, None, :], self.sin[pos][None, :, None, :]
        x1, x2 = x[..., :h], x[..., h:]
        return torch.cat([I.round_shift(x1 * c - x2 * s, 30), I.round_shift(x2 * c + x1 * s, 30)], -1)

    def kv_quant(self, k):
        """(…, d) at F_H -> (kq, rk): 16-bit plus shift; |kq << rk| < 2^31 is checked in check mode."""
        kq, rk = I.quant_po2(k)
        # spec limit: shifts above KV_SHIFT_MAX are an error on every device (the tensor-core attention
        # kernel keeps vq << rv in int32). Recorded in a device flag, so no host sync and graph-safe.
        torch.maximum(self.kv_flag, (rk.amax() > KV_SHIFT_MAX).to(torch.int32), out=self.kv_flag)
        if self.check:
            assert int(rk.max()) <= KV_SHIFT_MAX
        return kq, rk

    def _attention(self, q, kq, rk, vq, rv, mask):
        """q: (B, H, T, d) at F_H; cache tensors (B, KVH, S, ·). Returns (B, T, H*d) at F_H.
        Grouped-query heads are folded into the query axis, so K/V are never repeated."""
        B, H, T, d = q.shape
        rep = H // self.KVH
        qq, rq = I.quant_po2(q)
        qq = qq.reshape(B, self.KVH, rep * T, d)
        rq = rq.reshape(B, self.KVH, rep * T, 1)
        if mask is not None:
            mask = mask.repeat(rep, 1)
        o = attend(qq, rq, kq, rk, vq, rv, mask, self.cl, self.attn_lim_base)
        return o.reshape(B, H, T, d).transpose(1, 2).reshape(B, T, H * d)

    def _attention_decode_kernel(self, q, cache, pos):
        """Triton integer attention for one query position (equal to ``_attention``, tested)."""
        from .kernels import attn_decode
        B, _, H, d = q.shape
        rep = H // self.KVH
        qq, rq = I.quant_po2(q[:, 0])                               # (B, H, d)
        qq = qq.view(B, self.KVH, rep, d)
        rq = rq.view(B, self.KVH, rep, 1)
        o = attn_decode(qq, rq, cache["kq"], cache["rk"], cache["vq"], cache["rv"], pos[-1:] + 1,
                        self.cl, self.attn_lim_base)
        return o.view(B, 1, H * d)

    def _lin_fused(self, x, p, res=None):
        """Level 2: the tensor-core limb GEMM kernel. Level 1: the torch reference (``_int_mm`` limbs)."""
        if self.use_kernels:
            from .kernels import limb_linear
            return limb_linear(x, F_H, p, F_H, res=res)
        q, r = I.quant_po2(x)
        y = self._linear(q, F_H - r, p)
        return y if res is None else res + y

    def layer_fused(self, h, ly, B, pos, cache):
        """CUDA decode step (T == 1) with the fused Triton kernels; equal to ``layer`` (tested).
        Graph-capturable: the attention length comes from ``pos`` on the device."""
        from . import kernels as K
        H, KVH, d = self.H, self.KVH, self.d
        a = K.rmsnorm(h, ly["in_norm"], self.eps60)
        qkv = self._lin_fused(a, ly["qkv"])
        qq, rq = K.rope_quant_cache(qkv, self.cos, self.sin, pos, cache, H, KVH, d, self.kv_flag)
        rep = H // KVH
        o = K.attn_decode(qq.view(B, KVH, rep, d), rq.view(B, KVH, rep, 1), cache["kq"], cache["rk"],
                          cache["vq"], cache["rv"], pos[-1:] + 1, self.cl, self.attn_lim_base,
                          impl="tc" if self.use_kernels else "simt")
        h = self._lin_fused(o.view(B, H * d), ly["o"], res=h)
        a = K.rmsnorm(h, ly["post_norm"], self.eps60)
        gu = self._lin_fused(a, ly["gu"])
        return self._lin_fused(K.silu_mul(gu, gu.shape[1] // 2, self.l2e), ly["down"], res=h)

    def layer(self, h, ly, B, T, pos, cache=None, t0=None):
        """One decoder layer. h: (B*T, D) at F_H; pos: (T,) device positions.

        cache: dict with kq/rk/vq/rv tensors of shape (B, KVH, S_max, ·), written at ``pos``; None means
        a full causal sequence. With a cache and T == 1 on CUDA the step is graph-capturable: the
        attention length comes from ``pos`` on the device. Otherwise ``t0`` (python int) gives the
        first position."""
        if cache is not None and T == 1 and h.device.type == "cuda" and self.use_triton and not self.check:
            return self.layer_fused(h, ly, B, pos, cache)
        H, KVH, d = self.H, self.KVH, self.d
        a = self._rmsnorm(h, ly["in_norm"])
        q = self._qlinear(a, F_H, ly["q"]).view(B, T, H, d)
        k = self._qlinear(a, F_H, ly["k"]).view(B, T, KVH, d)
        v = self._qlinear(a, F_H, ly["v"]).view(B, T, KVH, d)
        q, k = self._rope(q, pos), self._rope(k, pos)
        kq, rk = self.kv_quant(k.transpose(1, 2))
        vq, rv = self.kv_quant(v.transpose(1, 2))
        fast = cache is not None and T == 1 and h.device.type == "cuda" and self.use_kernels
        if cache is not None:
            for name, val in (("kq", kq), ("rk", rk), ("vq", vq), ("rv", rv)):
                c = cache[name]
                c.index_copy_(2, pos, val.to(c.dtype))
        if fast:
            o = self._attention_decode_kernel(q, cache, pos)
        else:
            if cache is None:
                mask = torch.ones(T, T, dtype=torch.bool, device=h.device).tril()
            else:
                S = t0 + T
                kq, rk, vq, rv = (cache[n][:, :, :S].long() for n in ("kq", "rk", "vq", "rv"))
                mask = torch.ones(T, S, dtype=torch.bool, device=h.device).tril(t0) if T > 1 else None
            o = self._attention(q.transpose(1, 2), kq, rk, vq, rv, mask)
        h = h + self._qlinear(o.reshape(B * T, -1), F_H, ly["o"])
        a = self._rmsnorm(h, ly["post_norm"])
        g = self._qlinear(a, F_H, ly["gate"])
        u = self._qlinear(a, F_H, ly["up"])
        return h + self._qlinear(self._silu_mul(g, u), F_H, ly["down"])

    def head_logits(self, h, B, T):
        if h.is_cuda and self.use_triton and not self.check:
            from .kernels import rmsnorm
            a = rmsnorm(h, self.final_norm, self.eps60)
            return self._qlinear(a, F_H, self.head).view(B, T, -1)
        a = self._rmsnorm(h, self.final_norm)
        return self._qlinear(a, F_H, self.head).view(B, T, -1)

    # --- forward -------------------------------------------------------------------------------

    @torch.inference_mode()
    def forward_logits(self, tokens):
        """tokens: (B, T) int64 -> logits (B, T, V) int64 at F_H (full-sequence, causal)."""
        B, T = tokens.shape
        tokens = tokens.to(self.device)
        pos = torch.arange(T, device=self.device)
        h = self.emb[tokens].long().reshape(B * T, -1)
        for ly in self.layers:
            h = self.layer(h, ly, B, T, pos)
        return self.head_logits(h, B, T)

    def freqs(self, logits, prec=28):
        """Integer frequency table per position, summing to 2^prec, every symbol >= 1."""
        V = logits.shape[-1]
        delta = (logits - logits.amax(-1, keepdim=True)).clamp(min=-(32 << F_H))
        t = I.round_shift(delta * self.l2e, 30)                   # F_H (20) -> log2 F20
        e = I.exp2_neg(t)
        tot = (1 << prec) - V
        S = e.sum(-1, keepdim=True)
        f = 1 + torch.div(e * tot, S, rounding_mode="floor")
        rem = (1 << prec) - f.sum(-1, keepdim=True)
        # remainder to the most probable symbol, lowest index on ties (explicit, not argmax's choice)
        ar = torch.arange(V, device=e.device)
        am = torch.where(e == e.amax(-1, keepdim=True), ar, V).amin(-1, keepdim=True)
        return f.scatter_add(-1, am, rem)
