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
    return GPU_CODECS[request.param]()


@pytest.mark.parametrize("gpu_codec", list(GPU_CODECS), indirect=True)
@pytest.mark.parametrize("case", [c for c in CASES if c not in TEXT_ONLY])
def test_gpu_roundtrip(gpu_codec, case):
    data = CASES[case]
    assert gpu_codec.decompress(gpu_codec.compress(data)) == data
