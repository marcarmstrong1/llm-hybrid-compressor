"""Phase 4: integrity and self-description of v3 archives (GPU, RUN_GPU=1).

A determinism failure must be *detected* (IntegrityError / StackMismatchError), never returned as
silently wrong bytes.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT))

pytestmark = pytest.mark.skipif(os.environ.get("RUN_GPU") != "1", reason="set RUN_GPU=1")

MODEL = os.environ.get("V2_TEST_MODEL", "meta-llama/Llama-3.2-1B-Instruct")
# Real prose (repetitive text would be routed to zstd by the Scout), plus non-ASCII.
TEXT = (ROOT / "news_2025.txt").read_bytes()[:3000] + " Ünïcödé — 数据压缩 🙂.".encode()


@pytest.fixture(scope="module")
def codec():
    from gpu import claim_idle_gpu
    claim_idle_gpu()
    from llm_compressor.v2.codec import HybridV2
    return HybridV2(model_id=MODEL, batch=4, seg_len=64, mode="graph", cdf="triton", attn_bucket=128)


@pytest.fixture(scope="module")
def blob(codec):
    return codec.compress(TEXT)


def test_header_is_self_describing(codec, blob):
    from llm_compressor.v2 import codec as V
    h, _ = V.read_header(blob)
    assert (h["version"], h["model"], h["family"], h["cdf"], h["attn_bucket"], h["batch"]) == \
        (6, MODEL, "eager", "triton", 128, 4)
    assert h["stack_hash"] == codec.engine.stack_hash
    assert h["stack"] == codec.engine.stack and "torch=" in h["stack"]   # readable, not only a crc
    V._CODECS[(MODEL, 4, 28, "graph", "triton", 128, "cuda")] = codec  # reuse the loaded model
    assert V.decompress(blob) == TEXT


def _llm_payload_offset(blob):
    # The waves come last; flipping a bit in the final 64 bytes always hits rANS words.
    return len(blob) - 64


def test_corrupted_payload_is_detected(codec, blob):
    from llm_compressor.v2.container import IntegrityError
    bad = bytearray(blob)
    bad[_llm_payload_offset(blob)] ^= 0x10
    with pytest.raises(IntegrityError):
        codec.decompress(bytes(bad))


def test_table_divergence_is_detected_and_localized(codec, blob, monkeypatch):
    """Simulate a decoder whose logits differ slightly (another GPU, driver, library version)."""
    import torch
    from llm_compressor.v2.container import IntegrityError
    eng = codec.engine
    real = eng._forward_eager

    def noisy(inp, pos):
        out = real(inp, pos)
        return out + torch.where(pos > 20, 0.5, 0.0).to(out.dtype)[0] * (out > out.mean())

    monkeypatch.setattr(eng, "_fwd", noisy)
    monkeypatch.setattr(eng, "mode", "eager")  # graphs were captured with the real forward
    with pytest.raises(IntegrityError) as ei:
        codec.decompress(blob)
    assert ei.value.lanes and "wave" in str(ei.value)


def test_stack_mismatch_is_refused_then_allowed(codec, blob):
    from llm_compressor.v2.codec import StackMismatchError, read_header
    h, _ = read_header(blob)
    i = blob.index(h["stack_hash"].to_bytes(4, "little"))
    bad = bytearray(blob)
    bad[i] ^= 0xFF
    with pytest.raises(StackMismatchError) as e:
        codec.decompress(bytes(bad))
    assert codec.engine.stack in str(e.value) and "made on:" in str(e.value)   # says what to install
    assert codec.decompress(bytes(bad), allow_stack_mismatch=True) == TEXT


def test_v3_archive_without_stack_text_still_decodes(codec, blob):
    """v6 = v3 + the stack string: dropping the string and the version back to 3 gives a valid v3."""
    from llm_compressor.v2 import container as C
    from llm_compressor.v2.codec import StackMismatchError, read_header
    h, _ = read_header(blob)
    st = h["stack"].encode()
    i = blob.index(st)
    n = len(st)
    lenbytes = 1 if n < 128 else 2
    v3 = bytearray(blob[:i - lenbytes] + blob[i + n:])
    v3[2] = C.VERSION
    h3, _ = read_header(bytes(v3))
    assert h3["version"] == 3 and h3["stack"] is None and h3["stack_hash"] == h["stack_hash"]
    assert codec.decompress(bytes(v3)) == TEXT
    j = bytes(v3).index(h["stack_hash"].to_bytes(4, "little"))
    v3[j] ^= 0xFF
    with pytest.raises(StackMismatchError, match="records only the crc"):
        codec.decompress(bytes(v3))


def test_verify_falls_back_to_zstd(codec, monkeypatch):
    from llm_compressor.v2.codec import read_header
    eng = codec.engine
    real = eng.decode_wave
    calls = {"n": 0}

    def flaky(words, lengths, seg_len):
        calls["n"] += 1
        out = real(words, lengths, seg_len)
        if calls["n"] == 1:  # the first verification "fails"
            out[0] = out[0][:-1] + [out[0][-1] ^ 1]
        return out

    codec.verify = True
    try:
        monkeypatch.setattr(eng, "decode_wave", flaky)
        blob = codec.compress(TEXT)
        assert codec.last_stats["verify_fallback_runs"] == 1
        assert read_header(blob)[0]["flags"] & 1
        monkeypatch.setattr(eng, "decode_wave", real)
        assert codec.decompress(blob) == TEXT
    finally:
        codec.verify = False


def test_verify_clean_matches_unverified(codec, blob):
    codec.verify = True
    try:
        v = codec.compress(TEXT)
    finally:
        codec.verify = False
    assert codec.last_stats["verify_fallback_runs"] == 0
    from llm_compressor.v2.codec import read_header
    hv, rv = read_header(v)
    hb, rb = read_header(blob)
    assert v[rv.pos:] == blob[rb.pos:]  # identical except the flags byte
