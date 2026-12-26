"""Interleaved 64-bit rANS (after ryg_rans "rans64") for B lanes coded in lockstep.

Every lane has its own state; all lanes share one 32-bit word stream. Word order is defined so that the
decoder can process lanes in ascending order at every step:

  decoder, step t = 0, 1, ..., T-1:  for each active lane (ascending): decode, then renormalize
                                     (read at most one word)
  encoder, step t = T-1, ..., 0:     for each active lane (descending): renormalize (emit at most one
                                     word), then encode

The encoder appends words and the stream is reversed at the end. The final encoder states are flushed
as (hi, lo) pairs in ascending lane order at the head of the stream.

State x lies in [L, L << 32) = [2^31, 2^63). That fits signed int64, so the decoder can run as torch
ops on the GPU with no host sync per step.

The frequency tables are integer CDFs with total exactly 2^prec (see `logits_to_cdf`): cdf has shape
(B, V+1), cdf[:, 0] == 0 and cdf[:, V] == 2^prec, and every symbol has freq >= 1.
"""
import numpy as np

RANS_L = 1 << 31
MASK32 = 0xFFFFFFFF
DEFAULT_PREC = 28


def encode(starts, freqs, lengths, prec=DEFAULT_PREC):
    """Encode one wave.

    starts, freqs: (T, n) integer arrays; lane j is active at step t iff t < lengths[j].
    lengths: (n,) with n = the number of *real* lanes (padding lanes are not passed in).
    Returns a uint32 word array.
    """
    starts = np.asarray(starts, dtype=np.uint64)
    freqs = np.asarray(freqs, dtype=np.uint64)
    lengths = np.asarray(lengths, dtype=np.int64)
    T, n = starts.shape
    assert lengths.shape == (n,) and (lengths <= T).all()
    x = np.full(n, RANS_L, dtype=np.uint64)
    xmax_base = np.uint64((RANS_L >> prec) << 32)
    p = np.uint64(prec)
    s32 = np.uint64(32)
    chunks = []
    for t in range(T - 1, -1, -1):
        m = lengths > t
        if not m.any():
            continue
        f = freqs[t, m]
        s = starts[t, m]
        xm = x[m]
        emit = xm >= xmax_base * f
        if emit.any():
            chunks.append((xm[emit] & np.uint64(MASK32))[::-1].astype(np.uint32))
            xm[emit] >>= s32
        x[m] = ((xm // f) << p) + (xm % f) + s
    flush = np.empty(2 * n, dtype=np.uint32)  # descending lanes: lo, hi -> reversed: hi, lo ascending
    flush[0::2] = (x[::-1] & np.uint64(MASK32)).astype(np.uint32)
    flush[1::2] = (x[::-1] >> s32).astype(np.uint32)
    chunks.append(flush)
    return np.concatenate(chunks)[::-1].copy()


def decode_numpy(words, cdfs, lengths, prec=DEFAULT_PREC):
    """Reference CPU decoder (for tests). cdfs: (T, n, V+1) static tables. Returns (T, n) symbols."""
    words = np.asarray(words, dtype=np.uint64)
    lengths = np.asarray(lengths, dtype=np.int64)
    T, n, _ = cdfs.shape
    x = (words[0:2 * n:2] << np.uint64(32)) | words[1:2 * n:2]
    ptr = 2 * n
    mask = np.uint64((1 << prec) - 1)
    out = np.zeros((T, n), dtype=np.int64)
    for t in range(T):
        for j in range(n):  # ascending lanes
            if t >= lengths[j]:
                continue
            slot = x[j] & mask
            cdf = cdfs[t, j]
            sym = int(np.searchsorted(cdf, slot, side="right") - 1)
            s, f = np.uint64(cdf[sym]), np.uint64(cdf[sym + 1] - cdf[sym])
            x[j] = f * (x[j] >> np.uint64(prec)) + slot - s
            if x[j] < RANS_L:
                x[j] = (x[j] << np.uint64(32)) | words[ptr]
                ptr += 1
            out[t, j] = sym
    return out


class TorchDecoder:
    """Lockstep GPU decoder over B lanes, of which the first n are real."""

    def __init__(self, words, n, B, device, prec=DEFAULT_PREC):
        import torch
        self.torch = torch
        self.prec = prec
        w = torch.as_tensor(np.asarray(words, dtype=np.int64), device=device)
        self.n_words = w.numel()
        self.words = torch.cat([w, torch.zeros(B + 1, dtype=torch.int64, device=device)])
        x = torch.full((B,), RANS_L, dtype=torch.int64, device=device)
        x[:n] = (self.words[0:2 * n:2] << 32) | self.words[1:2 * n:2]
        self.x = x
        self.ptr = torch.tensor(2 * n, dtype=torch.int64, device=device)
        self.mask = (1 << prec) - 1

    def slots(self):
        return self.x & self.mask

    def step(self, cdf, active):
        """cdf: (B, V+1) int64; active: (B,) bool. Returns the (B,) decoded symbols (garbage if inactive)."""
        torch = self.torch
        slot = self.slots()
        sym = torch.searchsorted(cdf, slot.unsqueeze(1), right=True).squeeze(1) - 1
        s = cdf.gather(1, sym.unsqueeze(1)).squeeze(1)
        f = cdf.gather(1, (sym + 1).unsqueeze(1)).squeeze(1) - s
        self.advance(slot, s, f, active)
        return sym

    def advance(self, slot, s, f, active):
        """State update for decoded symbols with (start s, freq f) at the given slots."""
        torch = self.torch
        x = self.x
        x = torch.where(active, f * (x >> self.prec) + slot - s, x)
        need = active & (x < RANS_L)
        idx = self.ptr + torch.cumsum(need.to(torch.int64), 0) - 1
        w = self.words[idx.clamp(0, self.words.numel() - 1)]
        self.x = torch.where(need, (x << 32) | w, x)
        self.ptr = self.ptr + need.sum()


    def finish(self):
        """Integrity check, free of any stored bytes: a correct decode undoes every encoder step, so each
        lane ends in the encoder's initial state RANS_L and the stream is consumed exactly. Returns the
        list of lanes that did not (empty if the wave decoded cleanly). If the probability tables
        diverged, the first bad lane is the culprit; later lanes may be collateral, since they share
        the word stream."""
        bad = (self.x != RANS_L).nonzero().flatten().tolist()
        if int(self.ptr) != self.n_words and not bad:
            bad = list(range(self.x.numel()))  # stream not consumed exactly: cannot localize
        return bad


def logits_to_cdf(logits, prec=DEFAULT_PREC):
    """(B, V) logits -> (B, V+1) int64 CDF with total exactly 2^prec and every freq >= 1.

    Deterministic given bit-identical logits: fp32 softmax, float64 scale, floor, then the rounding
    remainder goes to the argmax token (whose freq is >= (2^prec - V) / V, far more than any remainder).
    """
    import torch
    B, V = logits.shape
    M = 1 << prec
    p = torch.softmax(logits.float(), dim=-1)
    f = torch.floor(p.double() * float(M - V)).to(torch.int64) + 1
    r = M - f.sum(-1, keepdim=True)
    f.scatter_add_(1, p.argmax(-1, keepdim=True), r)
    cdf = torch.zeros((B, V + 1), dtype=torch.int64, device=logits.device)
    torch.cumsum(f, dim=-1, out=cdf[:, 1:])
    return cdf
