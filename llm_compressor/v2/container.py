"""Container format (version 3; version 2 is still read) and the content-aware router (the "Scout").

Layout (all integers are LEB128 varints unless noted):

    magic  b"HZ" + version byte (3)
    model  registry code; 0 means custom, followed by len + utf-8 model id
    fingerprint  4 bytes LE: crc32 of model id, revision, dtype, prec, engine family. Checked on decode.
    v3: stack hash (4 bytes LE: crc32 of torch/CUDA/cuDNN/transformers/triton versions, GPU name and
        compute capability), mode family (1 byte: 0 eager/graph, 1 inductor), cdf (1 byte: 0 torch,
        1 triton), attn_bucket
    prec (1 byte), batch, seg_len
    v3: flags (1 byte; bit 0 = verified by decoding at encode time)
    n_runs, then per run: kind byte, n_bytes (original length), then
        RAW:  the bytes
        ZSTD: clen, data
        LLM:  n_tokens, crc32 (4 bytes LE) of the original bytes
    LLM section: n_waves, then per wave: n_words, then n_words uint32 LE

Version 4 is the portable integer mode (``llm_compressor.portable``): the same layout without the v3
engine fields (no stack hash: it decodes on any CPU or GPU):

    magic  b"HZ" + version byte (4)
    model, fingerprint (crc32 of model id, revision, hzint spec + weight bits, intops table hash,
    RoPE table hash, prec), prec (1 byte), batch, seg_len, flags (1 byte), then runs and waves as above.

Version 5 is version 4 with context carry: a varint ``carry`` (C > 0) follows seg_len. Segments are
then laid out stream-major (``segment_waves``): lane j codes consecutive segments in successive waves,
and from the second wave on each lane first runs the last C tokens of its earlier segments through the
model as uncoded context. A carry of 0 is written as version 4.

Version 6 is version 3 plus the encoder's software stack in plain text: right after the stack hash, a
varint length and the utf-8 ``engine.stack_description()`` string (torch, CUDA, cuDNN, transformers,
Triton versions, GPU name and compute capability). A stack mismatch can then say exactly which stack
decodes the archive, instead of only that the hash differs. The bf16 engines write v6; v3 is still read.

All LLM runs are tokenized separately, cut into segments of <= seg_len tokens, and the global segment
list is coded in waves of `batch` segments. The decoder rebuilds the segment layout from the run token
counts and (batch, seg_len), so the only per-wave cost is one varint.
"""
import struct
import zlib

import zstd

class IntegrityError(ValueError):
    """The decoder's probability tables diverged from the encoder's (detected by the rANS end state)."""

    def __init__(self, lanes, where=None):
        self.lanes = lanes
        self.where = where
        msg = "decoder diverged from encoder"
        if lanes:
            msg += f" in wave lanes {lanes[:8]}{'...' if len(lanes) > 8 else ''}"
        if where:
            msg += f"; first affected: {where}"
        super().__init__(msg + ". The decoding machine or software stack differs from the encoder's.")


MAGIC = b"HZ"
VERSION = 3
PORTABLE_VERSION = 4
CARRY_VERSION = 5   # portable + context carry
STACK_TEXT_VERSION = 6   # v3 + readable stack description
RAW, ZSTD, LLM = 0, 1, 2


def segment_waves(n_segs, batch, carry):
    """Which global segments each wave codes, in lane order. carry == 0: consecutive groups of ``batch``.
    carry > 0: stream-major, lane j codes segments j*W .. j*W+W-1, one per wave (W waves), so a lane's
    previous segment is always one wave earlier. The active lanes of every wave are a prefix 0..n-1."""
    if not carry:
        return [list(range(w, min(w + batch, n_segs))) for w in range(0, n_segs, batch)]
    W = -(-n_segs // batch)
    lanes = -(-n_segs // W) if n_segs else 0
    return [[j * W + w for j in range(lanes) if j * W + w < n_segs] for w in range(W)]


def carry_prefix(seg_tokens, k, lane_first, C, start_id):
    """The last C tokens of segments lane_first .. k-1 (a lane's earlier segments, in order), left-padded
    with start_id when there are fewer. seg_tokens(i) gives segment i's token ids."""
    out, i = [], k - 1
    while len(out) < C and i >= lane_first:
        out = list(seg_tokens(i)) + out
        i -= 1
    out = out[-C:]
    return [start_id] * (C - len(out)) + out

# Short codes for common models keep the header small (it matters for files of a few KB).
# Append only; never renumber.
MODEL_REGISTRY = {
    1: "meta-llama/Llama-3.1-8B-Instruct",
    2: "meta-llama/Llama-3.1-8B",
    3: "meta-llama/Llama-3.2-1B-Instruct",
    4: "meta-llama/Llama-3.2-3B-Instruct",
    5: "Qwen/Qwen3-0.6B",
    6: "Qwen/Qwen3-1.7B",
    7: "Qwen/Qwen3-4B",
    8: "Qwen/Qwen3-4B-Base",
    9: "Qwen/Qwen3-8B",
    10: "Qwen/Qwen2.5-0.5B-Instruct",
    11: "Qwen/Qwen2.5-1.5B-Instruct",
    12: "Qwen/Qwen2.5-3B-Instruct",
    13: "Qwen/Qwen2.5-7B",
    14: "mistralai/Mistral-7B-v0.3",
    15: "google/gemma-2-2b-it",
    16: "google/gemma-2-9b",
    17: "meta-llama/Llama-3.2-1B",
    18: "meta-llama/Llama-3.2-3B",
    19: "HuggingFaceTB/SmolLM2-135M",
    20: "HuggingFaceTB/SmolLM2-360M",
    21: "HuggingFaceTB/SmolLM2-1.7B",
    22: "Qwen/Qwen2.5-0.5B",
    23: "Qwen/Qwen2.5-1.5B",
    24: "Qwen/Qwen3-0.6B-Base",
    25: "Qwen/Qwen3-1.7B-Base",
    26: "google/gemma-3-270m",
    27: "google/gemma-3-1b-pt",
}
MODEL_CODES = {v: k for k, v in MODEL_REGISTRY.items()}


def put_varint(out: bytearray, v: int):
    assert v >= 0
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return


class Reader:
    def __init__(self, data: bytes):
        self.data = memoryview(data)
        self.pos = 0

    def varint(self) -> int:
        shift = v = 0
        while True:
            b = self.data[self.pos]
            self.pos += 1
            v |= (b & 0x7F) << shift
            if not b & 0x80:
                return v
            shift += 7

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise ValueError("truncated archive")
        b = bytes(self.data[self.pos:self.pos + n])
        self.pos += n
        return b

    def u8(self) -> int:
        return self.take(1)[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]


def crc32(b: bytes) -> int:
    return zlib.crc32(b) & 0xFFFFFFFF


# ---------------------------------------------------------------- Scout

def _utf8_boundary(data: bytes, i: int) -> int:
    """Smallest j >= i such that data[j] does not start inside a UTF-8 multi-byte sequence."""
    n = len(data)
    j = i
    while j < n and j - i < 4 and (data[j] & 0xC0) == 0x80:
        j += 1
    return j


def scout(data: bytes, block=2048, lo=1.05, hi=3.0):
    """Split `data` into routed runs [(kind, bytes)], merging adjacent blocks of the same kind.

    Text-like blocks (lo < zstd-1 ratio <= hi, valid UTF-8) go to the LLM. Highly redundant blocks
    (> hi) and noise (<= lo) go to zstd-19 (kept RAW if zstd does not help). Block edges snap to UTF-8
    character starts, so a multi-byte character is never split.
    """
    blocks, i, n = [], 0, len(data)
    while i < n:
        j = _utf8_boundary(data, min(i + block, n))
        blocks.append(data[i:j])
        i = j
    kinds = []
    for b in blocks:
        try:
            b.decode("utf-8")
            text = True
        except UnicodeDecodeError:
            text = False
        r = len(b) / max(len(zstd.compress(b, 1)), 1)
        kinds.append(LLM if text and lo < r <= hi else ZSTD)
    runs = []
    for k, b in zip(kinds, blocks):
        if runs and runs[-1][0] == k:
            runs[-1][1].extend(b)
        else:
            runs.append((k, bytearray(b)))
    return [(k, bytes(b)) for k, b in runs]


def pack_zstd_run(b: bytes):
    """ZSTD run payload, or RAW if compression does not help."""
    c = zstd.compress(b, 19)
    return (ZSTD, c) if len(c) < len(b) else (RAW, b)
