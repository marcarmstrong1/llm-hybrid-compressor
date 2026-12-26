"""hzip package: stream framing (CPU) and API / CLI round-trips (GPU, RUN_GPU=1)."""
import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from hzip import _Prepend, stream  # noqa: E402
from test_roundtrip import CASES  # noqa: E402

NEWS = (ROOT / "news_2025.txt").read_bytes()


# ------------------------------------------------------------------ CPU: framing
def _identity_stream(data, frame_bytes):
    out = io.BytesIO()
    stream.write_stream(stream.iter_frames(io.BytesIO(data), frame_bytes), out, lambda b: b"<" + b + b">")
    return out.getvalue()


def _identity_read(blob):
    out = io.BytesIO()
    stream.read_stream(io.BytesIO(blob), lambda b: b[1:-1], out)
    return out.getvalue()


@pytest.mark.parametrize("frame_bytes", [7, 64, 1000, 1 << 20])
@pytest.mark.parametrize("case", list(CASES) + ["news"])
def test_framing_roundtrip(case, frame_bytes):
    data = NEWS if case == "news" else CASES[case]
    assert _identity_read(_identity_stream(data, frame_bytes)) == data


def test_frames_do_not_split_utf8():
    data = ("é" * 5000 + "数据" * 3000).encode()
    for fb in (5, 64, 999):
        for frame in stream.iter_frames(io.BytesIO(data), fb):
            frame.decode("utf-8")  # raises if a character was split


def test_frames_prefer_newlines():
    frames = list(stream.iter_frames(io.BytesIO(NEWS), 4096))
    assert len(frames) > 2 and all(f.endswith(b"\n") for f in frames[:-1])


def test_truncated_and_corrupt_streams_are_rejected():
    blob = _identity_stream(NEWS, 4096)
    with pytest.raises(ValueError):
        _identity_read(blob[:-3])
    bad = bytearray(blob)
    bad[-1] ^= 1  # end-record CRC
    with pytest.raises(ValueError):
        _identity_read(bytes(bad))


def test_prepend_reader():
    r = _Prepend(b"abc", io.BytesIO(b"defg"))
    assert r.read(2) == b"ab" and r.read(3) == b"cde" and r.read() == b"fg"


# ------------------------------------------------------------------ GPU: API and CLI
gpu = pytest.mark.skipif(os.environ.get("RUN_GPU") != "1", reason="set RUN_GPU=1")


@gpu
@pytest.mark.parametrize("case", list(CASES))
def test_api_roundtrip(case):
    import hzip
    data = CASES[case]
    assert hzip.decompress(hzip.compress(data, batch=8)) == data


@gpu
def test_api_multi_frame_matches_bpc():
    import hzip
    one = hzip.compress(NEWS, batch=8)
    many = hzip.compress(NEWS, batch=8, frame_bytes=4096)
    assert hzip.decompress(many) == NEWS
    assert len(many) < 1.5 * len(one)  # small frames cost context, but stay sane


@gpu
def test_cli_end_to_end(tmp_path):
    from hzip.cli import main
    src = tmp_path / "news.txt"
    src.write_bytes(NEWS + CASES["binary"])
    assert main(["-q", "compress", str(src)]) == 0
    hz = tmp_path / "news.txt.hz"
    # text at ~0.8 bits/byte, plus the incompressible binary tail stored raw
    assert hz.exists() and hz.stat().st_size < len(NEWS) / 6 + len(CASES["binary"]) + 64
    assert main(["-q", "compress", str(src)]) == 1  # refuses to overwrite
    out = tmp_path / "back.txt"
    assert main(["-q", "decompress", str(hz), "-o", str(out)]) == 0
    assert out.read_bytes() == src.read_bytes()
    assert main(["info", str(hz)]) == 0

    bad = bytearray(hz.read_bytes())
    bad[len(bad) // 2] ^= 0x40  # inside the rANS words of the only frame
    (tmp_path / "bad.hz").write_bytes(bad)
    assert main(["-q", "decompress", str(tmp_path / "bad.hz"), "-o", str(tmp_path / "bad.txt")]) == 1
    assert not (tmp_path / "bad.txt").exists()  # no partial or wrong output left behind


@gpu
def test_cli_stdin_stdout():
    env = dict(os.environ)
    py = [sys.executable, "-m", "hzip.cli", "-q"]
    hz = subprocess.run(py + ["compress", "-"], input=NEWS, capture_output=True, env=env, cwd=ROOT, check=True)
    back = subprocess.run(py + ["decompress", "-"], input=hz.stdout, capture_output=True, env=env, cwd=ROOT,
                          check=True)
    assert back.stdout == NEWS
