"""Portable (integer engine, container v4) codec: byte-exact round trips, header, refusals, fallback.

CPU tests always run (small model, small batch). RUN_GPU=1 adds GPU-encode -> CPU-decode.
"""
import os
import random

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")

MODEL = "HuggingFaceTB/SmolLM2-135M"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "news_2025.txt"), "rb") as _f:
    NEWS = _f.read()[:1500]                 # real prose: the Scout sends it to the LLM
GPU = os.environ.get("RUN_GPU") == "1"

rng = random.Random(0)
CASES = {
    "empty": b"",
    "one_byte": b"a",
    "ascii": b"The quick brown fox jumps over the lazy dog.\n" * 8,
    "unicode": "Caf\u00e9 na\u00efve \u2014 \u201cquotes\u201d, \u65e5\u672c\u8a9e, emoji \U0001F600\n"
               .encode("utf-8") * 4,
    "binary": bytes(rng.randrange(256) for _ in range(3000)),
    "news": NEWS,
    "mixed": (b"Plain English text about compression, routing and archives. " * 3
              + bytes(rng.randrange(256) for _ in range(2500)) + "caf\u00e9 \u2014 fin.\n".encode()),
}


@pytest.fixture(scope="module")
def codec():
    from llm_compressor.v2.codec import HybridV2
    return HybridV2(model_id=MODEL, batch=4, portable=True, device="cpu", max_seg_len=256)


@pytest.mark.parametrize("case", list(CASES))
def test_cpu_roundtrip(codec, case):
    data = CASES[case]
    blob = codec.compress(data)
    assert codec.decompress(blob) == data


def test_header_is_v4_and_module_decompress(codec):
    from llm_compressor.v2 import codec as V2
    from llm_compressor.v2 import container as C
    data = NEWS
    blob = codec.compress(data)
    assert blob[:2] == C.MAGIC and blob[2] == C.PORTABLE_VERSION
    h, _ = V2.read_header(blob)
    assert h["portable"] and h["model"] == MODEL and h["fingerprint"] == codec.engine.fingerprint
    assert "stack_hash" not in h
    assert codec.last_stats["runs"]["llm"] >= 1
    assert V2.decompress(blob, device="cpu") == data


@pytest.fixture(scope="module")
def codec_carry():
    """Short segments so the test inputs need several waves (carry only acts from the second wave)."""
    from llm_compressor.v2.codec import HybridV2
    return HybridV2(model_id=MODEL, batch=4, portable=True, device="cpu", max_seg_len=256, seg_len=64,
                    carry=32)


@pytest.mark.parametrize("case", list(CASES))
def test_carry_roundtrip(codec_carry, case):
    data = CASES[case]
    blob = codec_carry.compress(data)
    assert codec_carry.decompress(blob) == data


def test_carry_header_layout_and_gain(codec, codec_carry):
    from llm_compressor.v2 import codec as V2
    from llm_compressor.v2 import container as C
    blob = codec_carry.compress(NEWS)
    h, _ = V2.read_header(blob)
    assert blob[2] == C.CARRY_VERSION and h["portable"] and h["carry"] == 32 and h["seg_len"] == 64
    assert codec_carry.last_stats["waves"] >= 2
    assert V2.decompress(blob, device="cpu") == NEWS       # module-level decode reads carry from the header
    saved = codec_carry.carry
    try:
        codec_carry.carry = 0
        plain = codec_carry.compress(NEWS)                   # same segments, no carry: version 4
        assert plain[2] == C.PORTABLE_VERSION and codec_carry.decompress(plain) == NEWS
    finally:
        codec_carry.carry = saved
    assert len(blob) < len(plain), (len(blob), len(plain))   # context helps


def test_carry_layout_helpers():
    from llm_compressor.v2 import container as C
    assert C.segment_waves(10, 4, 0) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert C.segment_waves(10, 4, 8) == [[0, 3, 6, 9], [1, 4, 7], [2, 5, 8]]
    assert C.segment_waves(3, 4, 8) == [[0, 1, 2]]          # one wave: same layout as without carry
    assert C.segment_waves(0, 4, 8) == []
    toks = {0: [1, 2], 1: [3, 4, 5], 2: [6]}
    assert C.carry_prefix(toks.__getitem__, 2, 0, 4, 0) == [2, 3, 4, 5]
    assert C.carry_prefix(toks.__getitem__, 2, 0, 7, 0) == [0, 0, 1, 2, 3, 4, 5]   # left-padded
    assert C.carry_prefix(toks.__getitem__, 2, 1, 4, 0) == [0, 3, 4, 5]            # lane starts at 1


def test_cpu_lane_trimming_is_exact(codec, monkeypatch):
    """The CPU runs only a wave's real lanes. That must give the bytes the full batch gives, both ways."""
    eng = codec.engine
    data = NEWS[:700]                       # fewer segments than lanes
    trimmed = codec.compress(data)
    monkeypatch.setattr(eng, "_lanes", lambda n: eng.batch)
    full = codec.compress(data)
    assert full == trimmed
    assert codec.decompress(trimmed) == data  # full-batch decode of a trimmed encode
    monkeypatch.undo()
    assert codec.decompress(full) == data
    eng._cache = None


def test_fingerprint_mismatch_refused(codec):
    blob = bytearray(codec.compress(NEWS))
    # the fingerprint follows magic, version and the 1-byte registry code
    assert blob[3] != 0
    blob[4] ^= 0xFF
    with pytest.raises(ValueError, match="portable fingerprint mismatch"):
        codec.decompress(bytes(blob))


def test_kv_range_error_falls_back_to_zstd(codec, monkeypatch):
    from llm_compressor.portable.engine import KVRangeError
    real = codec.engine.encode_wave
    calls = {"n": 0}

    def flaky(segs, seg_len):
        calls["n"] += 1
        if calls["n"] == 1:
            raise KVRangeError("forced")
        return real(segs, seg_len)

    monkeypatch.setattr(codec.engine, "encode_wave", flaky)
    data = NEWS
    blob = codec.compress(data)
    assert codec.last_stats["verify_fallback_runs"] >= 1 and codec.last_stats["runs"]["llm"] == 0
    monkeypatch.undo()
    assert codec.decompress(blob) == data


def test_hzip_dispatch_cpu():
    import hzip
    data = NEWS
    blob = hzip.compress(data, preset=None, model_id=MODEL, batch=4, portable=True, device="cpu",
                         max_seg_len=256)
    hzip._DECODE_OVERRIDES["device"] = "cpu"
    try:
        assert hzip.decompress(blob) == data
    finally:
        hzip._DECODE_OVERRIDES.clear()


@pytest.mark.skipif(not GPU, reason="set RUN_GPU=1")
def test_carry_gpu_encode_cpu_decode(codec_carry):
    from hzip.gpu import claim_idle_gpu
    claim_idle_gpu()
    from llm_compressor.v2.codec import HybridV2
    g = HybridV2(model_id=MODEL, batch=4, portable=True, device="cuda", max_seg_len=256, seg_len=64, carry=32)
    for data in (NEWS, CASES["mixed"], CASES["unicode"]):
        blob = g.compress(data)
        assert codec_carry.decompress(blob) == data
        assert codec_carry.compress(data) == blob


@pytest.mark.skipif(not GPU, reason="set RUN_GPU=1")
def test_gpu_encode_cpu_decode(codec):
    from hzip.gpu import claim_idle_gpu
    claim_idle_gpu()
    from llm_compressor.v2.codec import HybridV2
    g = HybridV2(model_id=MODEL, batch=4, portable=True, device="cuda", max_seg_len=256)
    data = NEWS + CASES["mixed"] + CASES["unicode"]
    blob = g.compress(data)
    assert g.decompress(blob) == data
    assert codec.decompress(blob) == data          # made on the GPU, decoded on the CPU
    assert codec.compress(data) == blob            # and the CPU encoder writes the same bytes


def _stepwise_prefill(self, pre, C):
    """The original carry prefix: C single decode steps (the reference for the batched prefill)."""
    import torch
    inp = torch.full((pre.shape[0],), self.start_id, dtype=torch.int64, device=self.device)
    for t in range(C):
        self.step_cdf(inp, t)
        inp = pre[:, t]
    return inp


def test_batched_prefill_equals_stepwise(codec_carry, monkeypatch):
    """The carry prefix runs as one batched forward; the archive must be byte-identical to running it
    as C single decode steps, and each decodes the other's archive."""
    from llm_compressor.portable.engine import IntLockstep
    data = NEWS + CASES["unicode"]
    fast = codec_carry.compress(data)
    monkeypatch.setattr(IntLockstep, "_prefill", _stepwise_prefill)
    slow = codec_carry.compress(data)
    assert slow == fast and codec_carry.decompress(fast) == data
