"""The .hz file format: a sequence of independent frames, so memory stays bounded on any input size.

    b"HZS" + version (1)
    per frame:  b"F", varint original length, varint blob length, blob (a v3 container, see
                llm_compressor/v2/container.py)
    end:        b"E", varint total original length, crc32 of all original bytes (4 bytes LE)

Frames are cut at a newline near the frame size when there is one (so no token or UTF-8 character
straddles a boundary), else at a UTF-8 character start. Each frame decodes on its own. Frames of a
few MB or more cost no BPC: segments are capped at 2048 tokens anyway.
"""
import struct
import zlib

FILE_MAGIC = b"HZS"
FILE_VERSION = 1
DEFAULT_FRAME_BYTES = 16 << 20
_SEARCH = 1 << 20  # look this far back from the frame end for a newline


def _put_varint(out, v):
    while True:
        b = v & 0x7F
        v >>= 7
        out.append(b | 0x80 if v else b)
        if not v:
            return


def _read_varint(f):
    shift = v = 0
    while True:
        c = f.read(1)
        if not c:
            raise ValueError("truncated .hz stream")
        v |= (c[0] & 0x7F) << shift
        if not c[0] & 0x80:
            return v
        shift += 7


def _read_exact(f, n):
    b = f.read(n)
    if len(b) != n:
        raise ValueError("truncated .hz stream")
    return b


def cut_point(buf):
    """Where to end a frame inside `buf` (which is followed by more data)."""
    nl = buf.rfind(b"\n", max(0, len(buf) - _SEARCH))
    if nl >= 0:
        return nl + 1
    i = len(buf)
    while i > 0 and len(buf) - i < 4 and (buf[i - 1] & 0xC0) == 0x80:
        i -= 1  # back off continuation bytes
    if i > 0 and buf[i - 1] >= 0xC0:
        i -= 1  # and the lead byte of the split character
    return i or len(buf)


def iter_frames(fin, frame_bytes=DEFAULT_FRAME_BYTES):
    """Yield the input as frame-sized byte strings."""
    carry = b""
    while True:
        chunk = fin.read(frame_bytes - len(carry))
        buf = carry + chunk
        if not chunk:
            if buf:
                yield buf
            return
        if len(buf) < frame_bytes:
            carry = buf  # short read (pipe): keep filling
            continue
        k = cut_point(buf)
        yield buf[:k]
        carry = buf[k:]


def is_stream(head: bytes):
    return head[:3] == FILE_MAGIC


def write_stream(frames, fout, compress_fn, on_frame=None):
    """frames: iterable of bytes. compress_fn(bytes) -> v3 blob. Returns (bytes in, bytes out)."""
    fout.write(FILE_MAGIC + bytes([FILE_VERSION]))
    n_in, n_out, crc = 0, 4, 0
    for i, data in enumerate(frames):
        blob = compress_fn(data)
        head = bytearray(b"F")
        _put_varint(head, len(data))
        _put_varint(head, len(blob))
        fout.write(head)
        fout.write(blob)
        n_in += len(data)
        n_out += len(head) + len(blob)
        crc = zlib.crc32(data, crc)
        if on_frame:
            on_frame(i, len(data), len(blob))
    tail = bytearray(b"E")
    _put_varint(tail, n_in)
    tail += struct.pack("<I", crc)
    fout.write(tail)
    return n_in, n_out + len(tail)


def iter_stream(fin):
    """Yield (original length, v3 blob) per frame; validates the end record lazily via `finish`."""
    head = _read_exact(fin, 4)
    if head[:3] != FILE_MAGIC:
        raise ValueError("not an .hz stream")
    if head[3] != FILE_VERSION:
        raise ValueError(f"unsupported .hz stream version {head[3]}")
    while True:
        tag = _read_exact(fin, 1)
        if tag == b"F":
            n = _read_varint(fin)
            blob = _read_exact(fin, _read_varint(fin))
            yield ("frame", n, blob)
        elif tag == b"E":
            total = _read_varint(fin)
            (crc,) = struct.unpack("<I", _read_exact(fin, 4))
            yield ("end", total, crc)
            return
        else:
            raise ValueError("corrupt .hz stream (bad record tag)")


def read_stream(fin, decompress_fn, fout, on_frame=None):
    """Decode a stream to fout. Returns bytes written. Raises ValueError on any inconsistency."""
    n_out, crc = 0, 0
    for i, rec in enumerate(iter_stream(fin)):
        if rec[0] == "frame":
            _, n, blob = rec
            data = decompress_fn(blob)
            if len(data) != n:
                raise ValueError(f"frame {i}: length {len(data)} != recorded {n}")
            fout.write(data)
            n_out += n
            crc = zlib.crc32(data, crc)
            if on_frame:
                on_frame(i, n, len(blob))
        else:
            _, total, want = rec
            if total != n_out or want != crc:
                raise ValueError("stream end record mismatch (truncated or corrupt archive)")
    return n_out
