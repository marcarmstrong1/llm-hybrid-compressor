"""Portable integer model: exact across backends and devices, valid frequency tables.

CPU tests need the cached SmolLM2-135M checkpoint (HF_HUB_OFFLINE=1 works) and are skipped
without it. The GPU comparison runs with RUN_GPU=1 and claims an idle GPU.
"""
import os

import numpy as np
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


@pytest.fixture(scope="module")
def engine(setup):
    torch, _, cpu, ids = setup
    from llm_compressor.portable.engine import IntLockstep
    dev = "cuda" if os.environ.get("RUN_GPU") == "1" else "cpu"
    return IntLockstep(MODEL, batch=4, device=dev, max_seg_len=128, check=True)


def test_step_matches_full_forward(setup, engine):
    """The KV-cache step gives the full-sequence tables for every prefix (lane 0), on its device."""
    torch, _, cpu, ids = setup
    T = 24
    full = cpu.freqs(cpu.forward_logits(ids[:, :T]))[0]
    engine._ensure_cache(T)
    toks = ids[0, :T].to(engine.device)
    for t in range(T):
        inp = toks[t].repeat(engine.batch)
        cdf = engine.step_cdf(inp, t)
        f = (cdf[:, 1:] - cdf[:, :-1]).cpu()
        assert torch.equal(f[0], full[t]), f"position {t}"
        assert torch.equal(f[1], f[0])  # lanes are independent: same input, same table


def test_wave_roundtrip_and_cross_device(setup, engine):
    torch, IntLM, cpu, ids = setup
    from llm_compressor.portable.engine import IntLockstep
    text = open(os.path.join(os.path.dirname(__file__), "..", "news_2025.txt"), encoding="utf-8").read()
    toks = engine.tokenize(text[:3000] + " Ünïcödé — 日本語")
    segs = [toks[0:40], toks[40:65], toks[65:66], toks[66:100]]
    words, info = engine.encode_wave(segs, 64)
    assert engine.decode_wave(words, [len(s) for s in segs], 64) == segs
    if engine.device.type == "cuda":  # decode the GPU-made wave on the CPU
        other = IntLockstep(MODEL, batch=4, device="cpu", max_seg_len=128)
        assert other.decode_wave(words, [len(s) for s in segs], 64) == segs
        w2, _ = other.encode_wave(segs, 64)
        assert np.array_equal(np.asarray(w2), np.asarray(words))


@pytest.mark.skipif(os.environ.get("RUN_GPU") != "1", reason="set RUN_GPU=1")
def test_cuda_graph_engine_matches_reference_and_cpu(setup):
    """The graph-captured GPU step equals the full-sequence CPU reference, and a wave it encodes
    decodes on the CPU."""
    torch, _, cpu, ids = setup
    from llm_compressor.portable.engine import IntLockstep
    g = IntLockstep(MODEL, batch=4, device="cuda", max_seg_len=128)
    assert g.use_graph
    T = 30
    full = cpu.freqs(cpu.forward_logits(ids[:, :T]))[0]
    g._ensure_cache(T)
    toks = ids[0, :T].cuda()
    for t in range(T):
        cdf = g.step_cdf(toks[t].repeat(4), t)
        assert torch.equal((cdf[0, 1:] - cdf[0, :-1]).cpu(), full[t]), f"position {t}"
    segs = [ids[0, :50].tolist(), ids[0, 50:70].tolist(), ids[0, 70:71].tolist()]
    words, _ = g.encode_wave(segs, 64)
    other = IntLockstep(MODEL, batch=4, device="cpu", max_seg_len=128)
    assert other.decode_wave(words, [len(s) for s in segs], 64) == segs


@pytest.mark.skipif(os.environ.get("RUN_GPU") != "1", reason="set RUN_GPU=1")
def test_kernel_level1_graph_engine_matches_reference_and_cpu(setup):
    """Kernel level 1 (what sm75 GPUs such as the T4 run: Triton kernels without int8 tl.dot, torch
    _int_mm GEMMs, CUDA-core attention, one CUDA graph), forced here on a newer GPU: equal to the CPU
    reference per position, and its waves equal the level-2 engine's bytes and decode on the CPU."""
    torch, _, cpu, ids = setup
    from llm_compressor.portable.engine import IntLockstep
    g = IntLockstep(MODEL, batch=4, device="cuda", max_seg_len=128)
    g.lm.set_kernel_level(1)
    g.use_graph = True
    T = 30
    full = cpu.freqs(cpu.forward_logits(ids[:, :T]))[0]
    g._ensure_cache(T)
    toks = ids[0, :T].cuda()
    for t in range(T):
        cdf = g.step_cdf(toks[t].repeat(4), t)
        assert torch.equal((cdf[0, 1:] - cdf[0, :-1]).cpu(), full[t]), f"position {t}"
    segs = [ids[0, :50].tolist(), ids[0, 50:70].tolist(), ids[0, 70:71].tolist()]
    words, _ = g.encode_wave(segs, 64)
    other = IntLockstep(MODEL, batch=4, device="cpu", max_seg_len=128)
    assert other.decode_wave(words, [len(s) for s in segs], 64) == segs
    g2 = IntLockstep(MODEL, batch=4, device="cuda", max_seg_len=128)
    if g2.lm.kernel_level == 2:
        w2, _ = g2.encode_wave(segs, 64)
        assert np.array_equal(np.asarray(w2), np.asarray(words))


def _derived(monkeypatch, tmp_path, **env):
    from transformers import AutoConfig
    from llm_compressor.portable import model as M
    monkeypatch.setenv("HZIP_CACHE_DIR", str(tmp_path))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    cfg = AutoConfig.from_pretrained(MODEL)
    return M.derived_tensors(MODEL, cfg, 16, M.resolve_revision(MODEL), 300)


def _same(a, b):
    import torch
    return set(a) == set(b) and all(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]) for k in a)


def test_model_cache_is_exact_and_self_checking(setup, monkeypatch, tmp_path, capsys):
    """The cached integer tensors equal a fresh derivation; a corrupted cache file is detected by its
    sha256 and rebuilt, never used (it would make archives no other machine can decode)."""
    fresh = _derived(monkeypatch, tmp_path / "none", HZIP_NO_CACHE="1")
    assert not (tmp_path / "none").exists()
    monkeypatch.delenv("HZIP_NO_CACHE")
    first = _derived(monkeypatch, tmp_path)           # derives and writes the cache
    (path,) = tmp_path.glob("*.safetensors")
    again = _derived(monkeypatch, tmp_path)           # loads it
    assert _same(fresh, first) and _same(fresh, again)
    raw = bytearray(path.read_bytes())
    raw[-1000] ^= 0x01                                # one bit inside the tensor data
    path.write_bytes(bytes(raw))
    capsys.readouterr()
    healed = _derived(monkeypatch, tmp_path)
    assert "rebuilding" in capsys.readouterr().err and _same(fresh, healed)
    assert path.read_bytes() != bytes(raw)            # rewritten


def test_model_cache_rope_rows_slice_exactly(setup, monkeypatch, tmp_path):
    from transformers import AutoConfig
    from llm_compressor.portable import model as M
    import torch
    monkeypatch.setenv("HZIP_CACHE_DIR", str(tmp_path))
    cfg = AutoConfig.from_pretrained(MODEL)
    rev = M.resolve_revision(MODEL)
    long = M.derived_tensors(MODEL, cfg, 16, rev, 300)
    d = cfg.hidden_size // cfg.num_attention_heads
    cos, sin = M.rope_tables(cfg, d, 300)
    assert torch.equal(long["rope.cos"], cos) and torch.equal(long["rope.sin"], sin)
