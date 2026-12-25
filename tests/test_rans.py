"""rANS coder tests (CPU only; the torch decoder runs on CPU tensors here)."""
import numpy as np
import pytest

from llm_compressor.v2 import rans


def random_cdfs(rng, T, n, V, prec):
    M = 1 << prec
    # Skewed distributions, like an LM's: a few large probabilities and a long tail of min-freq symbols.
    logits = rng.standard_normal((T, n, V)) * rng.uniform(0.5, 6.0, size=(T, n, 1))
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    f = np.floor(p * (M - V)).astype(np.int64) + 1
    am = p.argmax(-1)
    r = M - f.sum(-1)
    np.put_along_axis(f, am[..., None], np.take_along_axis(f, am[..., None], -1) + r[..., None], -1)
    cdf = np.zeros((T, n, V + 1), dtype=np.int64)
    cdf[..., 1:] = np.cumsum(f, -1)
    assert (cdf[..., -1] == M).all() and (f >= 1).all()
    return cdf, p


def sample(rng, p):
    T, n, V = p.shape
    c = p.cumsum(-1)
    u = rng.random((T, n, 1))
    return np.minimum((u > c).sum(-1), V - 1)


@pytest.mark.parametrize("prec", [16, 24, 28])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_roundtrip_numpy(prec, seed):
    rng = np.random.default_rng(seed)
    T, n, V = 60, 7, 300
    cdfs, p = random_cdfs(rng, T, n, V, prec)
    syms = sample(rng, p)
    lengths = rng.integers(1, T + 1, size=n)
    lengths[0] = T
    t_idx = np.arange(T)[:, None]
    starts = np.take_along_axis(cdfs, syms[..., None], -1)[..., 0]
    ends = np.take_along_axis(cdfs, syms[..., None] + 1, -1)[..., 0]
    words = rans.encode(starts, ends - starts, lengths, prec)
    out = rans.decode_numpy(words, cdfs, lengths, prec)
    active = t_idx < lengths[None, :]
    assert (out[active] == syms[active]).all()


def test_size_near_entropy():
    rng = np.random.default_rng(3)
    T, n, V, prec = 400, 4, 50, 28
    cdfs, p = random_cdfs(rng, T, n, V, prec)
    syms = sample(rng, p)
    starts = np.take_along_axis(cdfs, syms[..., None], -1)[..., 0]
    freqs = np.take_along_axis(cdfs, syms[..., None] + 1, -1)[..., 0] - starts
    words = rans.encode(starts, freqs, np.full(n, T), prec)
    info_bits = -np.log2(freqs / (1 << prec)).sum()
    overhead_bits = 32 * len(words) - info_bits
    assert overhead_bits < 64 * n + 32 * n + 1e-3 * info_bits  # flush + final-word slack


def test_torch_decoder_matches():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(4)
    T, n, B, V, prec = 50, 5, 8, 200, 28
    cdfs, p = random_cdfs(rng, T, n, V, prec)
    syms = sample(rng, p)
    lengths = np.array([50, 10, 33, 50, 1])
    starts = np.take_along_axis(cdfs, syms[..., None], -1)[..., 0]
    freqs = np.take_along_axis(cdfs, syms[..., None] + 1, -1)[..., 0] - starts
    words = rans.encode(starts, freqs, lengths, prec)
    dec = rans.TorchDecoder(words, n, B, "cpu", prec)
    pad = np.zeros((B - n, V + 1), dtype=np.int64)
    pad[:, 1:] = 1 << prec  # all mass on symbol 0 for padding lanes
    for t in range(T):
        cdf = torch.as_tensor(np.concatenate([cdfs[t], pad]))
        active = torch.as_tensor(np.concatenate([lengths > t, np.zeros(B - n, bool)]))
        got = dec.step(cdf, active).numpy()[:n]
        m = lengths > t
        assert (got[m] == syms[t, m]).all()


def test_logits_to_cdf_properties():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(6, 1000, generator=g) * 8
    logits[0] = -1e4  # flat distribution
    logits[1, 5] = 1e4  # one-hot
    cdf = rans.logits_to_cdf(logits, 28)
    f = cdf[:, 1:] - cdf[:, :-1]
    assert (cdf[:, 0] == 0).all() and (cdf[:, -1] == 1 << 28).all() and (f >= 1).all()
    assert torch.equal(cdf, rans.logits_to_cdf(logits.clone(), 28))
