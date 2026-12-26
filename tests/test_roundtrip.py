"""Byte-exact round-trip tests.

CPU codecs always run. GPU codecs run only with RUN_GPU=1 (they claim an idle GPU via bench/gpu.py
and are slow: hybrid-v1 does about 100 B/s).

    pytest -q tests/
    RUN_GPU=1 pytest -q tests/ -k hybrid
"""
import os
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT))

from adapters import CPU_CODECS, GPU_CODECS  # noqa: E402

rng = random.Random(0)
CASES = {
    "empty": b"",
    "one_byte": b"a",
    "ascii": b"The quick brown fox jumps over the lazy dog.\n" * 20,
    "crlf": b"line one\r\nline two\r\n\r\nend",
    "unicode": "Caf\u00e9 na\u00efve \u2014 \u201cquotes\u201d, \u65e5\u672c\u8a9e, emoji \U0001F600\n"
               .encode("utf-8") * 10,
    # A 3-byte UTF-8 character straddling the 2048-byte block boundary used by hybrid-v1.
    "utf8_split_2048": b"x" * 2047 + "\u2019".encode("utf-8") + b" tail text",
    "leading_space": b"   leading spaces and trailing   ",
    "binary": bytes(rng.randrange(256) for _ in range(3000)),
}
TEXT_ONLY = {"binary"}  # hybrid-v1's API is str-only; binary input is a known limitation
# Mixed content: text, a binary blob, then more text (exercises routing and run merging).
CASES["mixed"] = (b"Plain English text about compression, routing and archives. " * 3
                  + bytes(rng.randrange(256) for _ in range(2500)) + "caf\u00e9 \u2014 fin.\n".encode())


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("codec_name", list(CPU_CODECS))
def test_cpu_roundtrip(codec_name, case):
    codec = CPU_CODECS[codec_name]()
    data = CASES[case]
    assert codec.decompress(codec.compress(data)) == data


@pytest.fixture(scope="module")
def gpu_codec(request):
    if os.environ.get("RUN_GPU") != "1":
        pytest.skip("set RUN_GPU=1 to run GPU codecs")
    from gpu import claim_idle_gpu
    claim_idle_gpu()
    if request.param in V2_VARIANTS:  # small model + small batch keeps the test quick
        return GPU_CODECS["hybrid-v2"](
            model=os.environ.get("V2_TEST_MODEL", "meta-llama/Llama-3.2-1B-Instruct"), batch=4,
            **V2_VARIANTS[request.param])
    return GPU_CODECS[request.param]()


# Engine variants: each changes the computation, so each needs its own round-trip coverage.
V2_VARIANTS = {
    "hybrid-v2": {},
    "hybrid-v2:graph-triton": {"mode": "graph", "cdf": "triton"},
    "hybrid-v2:graph-bucket": {"mode": "graph", "attn_bucket": 128},
}


GPU_UNDER_TEST = os.environ.get("GPU_CODECS", ",".join(V2_VARIANTS)).split(",")


@pytest.mark.parametrize("gpu_codec", GPU_UNDER_TEST, indirect=True)
@pytest.mark.parametrize("case", list(CASES))
def test_gpu_roundtrip(gpu_codec, case):
    if case in TEXT_ONLY | {"mixed"} and gpu_codec.name == "hybrid-v1":
        pytest.skip("hybrid-v1 is text-only")
    data = CASES[case]
    assert gpu_codec.decompress(gpu_codec.compress(data)) == data


# "graph" shares the "eager" fingerprint family, so it must produce byte-identical archives. A model
# whose step keeps host-side state (e.g. a sliding-window cache position in a Python int) breaks
# this silently: graph archives still round-trip in graph mode but are wrong, and fail under eager.
EQUIV_MODELS = os.environ.get("V2_EQUIV_MODELS", "meta-llama/Llama-3.2-1B-Instruct").split(",")
EQUIV_TEXT = ("The committee met on Tuesday to review the proposal. " * 3
              + "Ünïcödé — résumé, naïve café; 数据压缩 and emoji 🙂. " + CASES["ascii"].decode("latin-1")
              ).encode()


@pytest.mark.parametrize("model", EQUIV_MODELS)
@pytest.mark.parametrize("cdf", ["torch", "triton"])
def test_graph_matches_eager(model, cdf):
    if os.environ.get("RUN_GPU") != "1":
        pytest.skip("set RUN_GPU=1 to run GPU codecs")
    from gpu import claim_idle_gpu
    claim_idle_gpu()
    archives = {}
    for mode in ("eager", "graph"):
        codec = GPU_CODECS["hybrid-v2"](model=model, batch=4, mode=mode, cdf=cdf)
        archives[mode] = codec.compress(EQUIV_TEXT)
        del codec
    assert archives["eager"] == archives["graph"]
