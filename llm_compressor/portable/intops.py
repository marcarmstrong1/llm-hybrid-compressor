"""Exact integer primitives for the portable (device-independent) model.

Every function here is defined by integer arithmetic only, so its result is the same on any CPU or
GPU, with any library version, in any evaluation order. Two matmul backends are provided and must
agree bit for bit:

- ``limb``: int8 limb GEMMs through ``torch._int_mm`` (int8 x int8 -> int32, exact), combined in int64.
  Fast on GPUs with int8 tensor cores, and on CPUs with VNNI/AMX/I8MM.
- ``fp64``: a float64 matmul of integer-valued operands. Exact as long as every partial sum stays below
  2^53 in magnitude, because then no floating-point operation ever rounds, whatever the order or FMA use.
  Callers must respect the stated bounds; ``check=True`` asserts them.

Conventions: tensors are int64 unless stated. A fixed-point value with F fractional bits is the
integer round(v * 2^F). Rounding is always round-half-up: ``(x + 2^(s-1)) >> s`` with an arithmetic
(flooring) shift.
"""
import hashlib
import math

import torch

EXACT_FP64 = 2 ** 53

# ---------------------------------------------------------------------------------------------
# shifts and rounding


def round_shift(x, s):
    """round(x / 2^s) for s >= 0 (int or tensor, broadcastable). s is clamped to <= 62."""
    if isinstance(s, int):
        if s <= 0:
            return x << (-s) if s < 0 else x
        s = min(s, 62)
        return (x + (1 << (s - 1))) >> s
    s = s.clamp(max=62)
    pos = s.clamp(min=0)
    bias = torch.where(pos > 0, torch.ones_like(pos) << (pos - 1).clamp(min=0), torch.zeros_like(pos))
    right = (x + bias) >> pos
    left = x << (-s).clamp(min=0)
    return torch.where(s >= 0, right, left)


def div_round(a, b):
    """round(a / b) for b > 0, half up. Exact integer division."""
    return torch.div(2 * a + b, 2 * b, rounding_mode="floor")


def bitlen(x):
    """Number of bits of |x| (0 for 0), elementwise, exact. Uses an fp64 estimate plus integer fix-up."""
    a = x.abs()
    est = torch.where(a > 0, torch.floor(torch.log2(a.double())).long() + 1, torch.zeros_like(a))
    # fix-up: est must satisfy 2^(est-1) <= a < 2^est
    est = est - ((a > 0) & ((torch.ones_like(a) << (est - 1).clamp(min=0)) > a)).long()
    est = est + ((torch.ones_like(a) << est.clamp(max=62)) <= a).long()
    return est


def isqrt(n):
    """floor(sqrt(n)) for 0 <= n < 2^62, elementwise, exact (fp64 estimate plus integer fix-up)."""
    s = torch.sqrt(n.double()).long()
    for _ in range(2):
        s = s - (s * s > n).long()
        s = s + ((s + 1) * (s + 1) <= n).long()
    return s


Q16_MAX = 127 * 256 + 127   # 32639: the largest 16-bit value whose int8 limbs both fit (see _limbs8)


def quant_po2(x, qmax=Q16_MAX, dim=-1):
    """Per-slice power-of-two quantization: returns (q, r) with q = round(x / 2^r), |q| <= qmax and
    r >= 0 the smallest shift that fits. r has x's shape with ``dim`` kept as size 1."""
    m = x.abs().amax(dim=dim, keepdim=True)
    r = (bitlen(m) - int(qmax).bit_length()).clamp(min=0)
    for _ in range(2):  # at most two extra halvings are ever needed
        over = round_shift(m, r) > qmax
        r = r + over.long()
    return round_shift(x, r), r


# ---------------------------------------------------------------------------------------------
# exact matmul


def _limbs8(x):
    """Split |x| <= Q16_MAX into signed int8 limbs: x = hi * 256 + lo, lo in [-128, 127], |hi| <= 127."""
    lo = ((x + 128) & 255) - 128
    hi = (x - lo) >> 8
    return hi.to(torch.int8), lo.to(torch.int8)


def _int_mm(a, bt):
    """int8 a (M,K) @ bt.T, with bt int8 (N,K) contiguous -> int64 (M,N), exact. Pads M to > 16 and
    K, N to multiples of 8 (CUDA requirements); the weight operand is passed column-major."""
    M, K = a.shape
    N = bt.shape[0]
    Mp = max(17, M + (-M) % 8)
    Kp, Np = K + (-K) % 8, N + (-N) % 8
    if (Mp, Kp) != (M, K):
        a = torch.nn.functional.pad(a, (0, Kp - K, 0, Mp - M))
    if (Np, Kp) != (N, K):
        bt = torch.nn.functional.pad(bt, (0, Kp - K, 0, Np - N))
    return torch._int_mm(a.contiguous(), bt.t())[:M, :N].long()


class IntWeight:
    """An integer weight matrix (out, in) with |w| < 2^(bits-1), stored for both backends.

    Storage is compact and exact: int16 (int8 for bits <= 8), never int64. On CUDA, once the int8 limbs
    the kernels read have been built, the compact copy is dropped as well (the limbs represent it exactly
    and ``w`` rebuilds it on demand). ``view`` gives a row slice that shares its parent's storage."""

    def __init__(self, w, bits):
        assert not w.dtype.is_floating_point and w.abs().max() <= (127 if bits <= 8 else Q16_MAX)
        self.bits, self.shape = bits, tuple(w.shape)
        self._w = w.to(torch.int8 if bits <= 8 else torch.int16).contiguous()
        self._limbs = None
        self._f64 = None
        self._parent = None

    @classmethod
    def view(cls, parent, o, k):
        """Rows [o, o + k) of ``parent``, sharing its storage, limbs and fp64 copy."""
        out = cls.__new__(cls)
        out.bits, out.shape = parent.bits, (k, parent.shape[1])
        out._w = out._limbs = out._f64 = None
        out._parent, out._rows = parent, (o, o + k)
        return out

    def to(self, device):
        assert self._parent is None, "move the parent weight, not a view"
        out = IntWeight.__new__(IntWeight)
        out.bits, out.shape, out._w = self.bits, self.shape, self._compact().to(device)
        out._limbs = out._f64 = out._parent = None
        return out

    def _compact(self):
        if self._w is not None:
            return self._w
        (hi, _), *rest = self._limbs            # rebuild from the limbs (exact)
        return hi.to(torch.int16) if not rest else (hi.to(torch.int16) << 8) + rest[0][0].to(torch.int16)

    @property
    def w(self):
        """The weights as int64 (a new tensor, or a view for a row slice)."""
        if self._parent is not None:
            a, b = self._rows
            return self._parent.w[a:b]
        return self._compact().long()

    def limbs(self):
        if self._parent is not None:
            a, b = self._rows
            return [(l[a:b], s) for l, s in self._parent.limbs()]
        if self._limbs is None:
            wt = self._compact()  # (out, in), contiguous: _int_mm passes it column-major
            if self.bits <= 8:
                self._limbs = [(wt.to(torch.int8).contiguous(), 0)]
            else:
                hi, lo = _limbs8(wt)              # exact in int16 (|w| + 128 <= 32767)
                self._limbs = [(hi.contiguous(), 8), (lo.contiguous(), 0)]
            if wt.is_cuda:
                self._w = None                    # the limbs are an exact copy
        return self._limbs

    def f64(self):
        if self._parent is not None:
            a, b = self._rows
            return self._parent.f64()[:, a:b]
        if self._f64 is None:
            self._f64 = self._compact().t().double().contiguous()
        return self._f64


def imatmul(x, w: IntWeight, backend="limb", check=False):
    """Exact x (M, K) @ w.T -> (M, N) int64, for |x| <= Q16_MAX (16-bit activations)."""
    M, K = x.shape
    if check:
        assert x.abs().max() <= Q16_MAX
        assert (1 << 15) * (1 << (w.bits - 1)) * K < EXACT_FP64
    if backend == "fp64":
        return (x.double() @ w.f64()).long()
    xh, xl = _limbs8(x)
    acc = None
    for wl, ws in w.limbs():
        part = (_int_mm(xh, wl) << (8 + ws)) + (_int_mm(xl, wl) << ws)
        acc = part if acc is None else acc + part
    return acc


def fp64_bmm(a, b, bound_bits):
    """Exact batched matmul of integer tensors via fp64; caller guarantees |partial sums| < 2^bound_bits
    with bound_bits <= 53."""
    assert bound_bits <= 53
    return torch.matmul(a.double(), b.double()).long()


# ---------------------------------------------------------------------------------------------
# exp2 tables (frozen numerics, generated exactly with mpmath and checked by hash)

EXP_FRAC = 20      # t in fixed point with 20 fractional bits (log2 domain)
EXP_OUT = 30       # exp2 result in Q.30
_T1 = _T2 = None
EXP_TABLE_SHA = None


def _exp_tables():
    global _T1, _T2, EXP_TABLE_SHA
    if _T1 is None:
        import mpmath
        mpmath.mp.prec = 200
        one = 1 << EXP_OUT
        t1 = [int(mpmath.nint(mpmath.power(2, -mpmath.mpf(i) / 1024) * one)) for i in range(1024)]
        t2 = [int(mpmath.nint(mpmath.power(2, -mpmath.mpf(j) / (1 << 20)) * one)) for j in range(1024)]
        _T1, _T2 = torch.tensor(t1), torch.tensor(t2)
        EXP_TABLE_SHA = hashlib.sha256(repr((t1, t2)).encode()).hexdigest()[:16]
    return _T1, _T2


_DEV_TABLES = {}


def exp_tables_on(device):
    """The exp2 tables on ``device`` (cached, so graph capture never copies host memory)."""
    key = str(device)
    if key not in _DEV_TABLES:
        t1, t2 = _exp_tables()
        _DEV_TABLES[key] = (t1.to(device), t2.to(device))
    return _DEV_TABLES[key]


def exp2_neg(t):
    """2^(t / 2^20) in Q.30 for t <= 0 (int64), exact table-based. Inputs below -62 * 2^20 give 0."""
    t1, t2 = exp_tables_on(t.device)
    u = (-t).clamp(min=0)
    n = u >> EXP_FRAC
    f = u & ((1 << EXP_FRAC) - 1)
    v = (t1[f >> 10] * t2[f & 1023] + (1 << 29)) >> 30
    return torch.where(n > 62, torch.zeros_like(v), round_shift(v, n.clamp(max=62)))


def q30(x):
    """A real constant as a Q.30 integer (computed with mpmath; exact rounding)."""
    import mpmath
    mpmath.mp.prec = 200
    return int(mpmath.nint(mpmath.mpf(x) * (1 << 30)))


LOG2E_Q30 = None


def log2e_q30():
    global LOG2E_Q30
    if LOG2E_Q30 is None:
        import mpmath
        mpmath.mp.prec = 200
        LOG2E_Q30 = int(mpmath.nint(mpmath.log(mpmath.e, 2) * (1 << 30)))
    return LOG2E_Q30


def spec_hash():
    """Hash of every frozen table/constant this module defines. Goes into portable archives."""
    _exp_tables()
    return hashlib.sha256(f"{EXP_TABLE_SHA}:{log2e_q30()}".encode()).hexdigest()[:16]


def ceil_sqrt_int(n: int) -> int:
    r = math.isqrt(n)
    return r if r * r == n else r + 1
