"""Hybrid-LLM v2 codec: bytes -> bytes, lossless, same-machine deterministic.

Use `HybridV2(...).compress(data)` to encode, and `decompress(blob)` (module level) to decode: it reads
the model and engine settings from the archive header and builds a matching codec.
"""
import math
import struct

import numpy as np

from . import container as C
from .container import LLM, RAW, ZSTD, IntegrityError, Reader, put_varint

CDF_CODES = {"torch": 0, "triton": 1}
FAMILY_CODES = {"eager": 0, "inductor": 1}  # "graph" replays eager's kernels: same family
FLAG_VERIFIED = 1


class StackMismatchError(ValueError):
    """The archive was made on a different software/hardware stack (see engine.stack_description)."""


def auto_seg_len(n_tokens, batch, lo=256, hi=2048, multiple=64):
    """Longest segments that still fill one wave, clamped to [lo, hi]. Longer = better BPC, fewer lanes."""
    want = math.ceil(n_tokens / batch) if n_tokens else lo
    return int(min(hi, max(lo, multiple * math.ceil(want / multiple))))


def read_header(blob: bytes):
    """Parse the archive header. Returns (dict of settings, Reader positioned at the runs)."""
    rd = Reader(blob)
    if rd.take(2) != C.MAGIC:
        raise ValueError("not a Hybrid-LLM v2 archive")
    ver = rd.u8()
    if ver not in (2, 3, C.PORTABLE_VERSION, C.CARRY_VERSION, C.STACK_TEXT_VERSION):
        raise ValueError(f"unsupported archive version {ver}")
    h = {"version": ver, "portable": ver in (C.PORTABLE_VERSION, C.CARRY_VERSION)}
    code = rd.varint()
    h["model"] = C.MODEL_REGISTRY[code] if code else rd.take(rd.varint()).decode()
    h["fingerprint"] = rd.u32()
    if ver in (3, C.STACK_TEXT_VERSION):
        h["stack_hash"] = rd.u32()
        h["stack"] = rd.take(rd.varint()).decode() if ver == C.STACK_TEXT_VERSION else None
        h["family"] = {v: k for k, v in FAMILY_CODES.items()}[rd.u8()]
        h["cdf"] = {v: k for k, v in CDF_CODES.items()}[rd.u8()]
        h["attn_bucket"] = rd.varint()
    h["prec"], h["batch"], h["seg_len"] = rd.u8(), rd.varint(), rd.varint()
    h["carry"] = rd.varint() if ver == C.CARRY_VERSION else 0
    h["flags"] = rd.u8() if ver >= 3 else 0
    h["bf16"] = ver in (3, C.STACK_TEXT_VERSION)   # the stack-bound engines (v3 engine fields)
    return h, rd


def _engine_desc(h):
    """The decode-side settings an archive needs (used for the codec cache key)."""
    if h["portable"]:
        return dict(model_id=h["model"], batch=h["batch"], prec=h["prec"], portable=True)
    mode = "graph" if h["family"] == "eager" else h["family"]
    return dict(model_id=h["model"], batch=h["batch"], prec=h["prec"], mode=mode, cdf=h["cdf"],
                attn_bucket=h["attn_bucket"])


_CODECS = {}


def decompress(blob: bytes, device="cuda", allow_stack_mismatch=False, **kw) -> bytes:
    """Decode an archive with a codec configured from its header (cached per configuration)."""
    h, _ = read_header(blob)
    if h["version"] < 3:
        raise ValueError("version-2 archives do not record engine settings: decode them with "
                         "HybridV2(...).decompress() configured like the encoder")
    desc = _engine_desc(h)
    key = (tuple(sorted(desc.items())), device)
    if key not in _CODECS:
        _CODECS.clear()  # one model resident at a time
        _CODECS[key] = HybridV2(device=device, **desc, **kw)
    return _CODECS[key].decompress(blob, allow_stack_mismatch=allow_stack_mismatch)


class HybridV2:
    def __init__(self, model_id="meta-llama/Llama-3.1-8B-Instruct", batch=64, seg_len="auto",
                 max_seg_len=2048, prec=28, device="cuda", dtype=None, mode="eager", attn_bucket=0, cdf="torch",
                 scout_block=2048, scout_lo=1.05, scout_hi=3.0, verify=False, portable=False, wbits=16,
                 carry=0):
        """verify: decode every wave right after encoding it (about 2x compress time) and send any run
        that does not reproduce to zstd. Guards against a non-deterministic engine on this machine.

        portable: use the integer engine (``llm_compressor.portable``, container v4). Its archives decode
        bit-exactly on any CPU or GPU; mode/cdf/attn_bucket/dtype do not apply.

        carry: tokens of context carried into each segment from the same lane's previous segment
        (portable only; container v5). Only inputs that need more than one wave benefit."""
        import torch

        self.portable = portable
        if carry and not portable:
            raise ValueError("carry is implemented for the portable engine only")
        self.carry = int(carry)
        if portable:
            from ..portable.engine import IntLockstep
            self.engine = IntLockstep(model_id, batch=batch, device=device, wbits=wbits,
                                      max_seg_len=max_seg_len, prec=prec)
        else:
            from .engine import LockstepLM
            self.engine = LockstepLM(model_id, batch=batch, device=device, dtype=dtype or torch.bfloat16,
                                     prec=prec, mode=mode, attn_bucket=attn_bucket, cdf=cdf)
        self.model_id = model_id
        self.batch = batch
        self.seg_len = seg_len
        self.max_seg_len = max_seg_len
        self.prec = prec
        self.verify = verify
        self.scout_args = dict(block=scout_block, lo=scout_lo, hi=scout_hi)
        self.last_stats = {}

    # ------------------------------------------------------------ helpers
    def _segments(self, token_counts, seg_len):
        """Global segment layout: list of (run_index, start, length)."""
        segs = []
        for r, n in token_counts:
            for i in range(0, n, seg_len):
                segs.append((r, i, min(seg_len, n - i)))
        return segs

    def _prefixes(self, idx, w, n_segs, seg_toks, carry=None):
        """Carry prefixes for the segments ``idx`` of wave w (None if this wave has none)."""
        carry = self.carry if carry is None else carry
        if not carry or w == 0:
            return None
        W = -(-n_segs // self.batch)
        start = self.engine.start_id
        return [C.carry_prefix(seg_toks, k, (k // W) * W, carry, start) for k in idx]

    def params(self):
        return {"model": self.model_id, "batch": self.batch, "seg_len": self.seg_len,
                "max_seg_len": self.max_seg_len,
                "prec": self.prec, "mode": self.engine.mode,
                "attn_bucket": self.engine.attn_bucket, "cdf": self.engine.cdf, "verify": self.verify,
                "portable": self.portable, "carry": self.carry}

    def _encode_llm(self, runs):
        """Encode all LLM runs. Returns (seg_len, waves, info_bits, failed run indices)."""
        eng = self.engine
        token_counts = [(i, len(r[2])) for i, r in enumerate(runs) if r[0] == LLM]
        n_tokens = sum(n for _, n in token_counts)
        cap = min(self.max_seg_len, eng.max_seg_len or self.max_seg_len) - self.carry
        seg_len = (auto_seg_len(n_tokens, self.batch, hi=cap)
                   if self.seg_len == "auto" else int(self.seg_len))
        assert seg_len + self.carry <= (eng.max_seg_len or seg_len + self.carry)
        segs = self._segments(token_counts, seg_len)
        B = self.batch
        seg_toks = lambda k: runs[segs[k][0]][2][segs[k][1]:segs[k][1] + segs[k][2]]  # noqa: E731
        waves, info_bits, failed = [], 0.0, set()
        for w, idx in enumerate(C.segment_waves(len(segs), B, self.carry)):
            layout = [segs[k] for k in idx]
            toks = [seg_toks(k) for k in idx]
            prefix = self._prefixes(idx, w, len(segs), seg_toks)
            kw = {"prefix": prefix} if prefix else {}
            if self.portable:
                from ..portable.engine import KVRangeError
                try:
                    words, bits = eng.encode_wave(toks, seg_len, **kw)
                except KVRangeError:  # outside the integer spec's range: these runs go to zstd
                    failed |= {r for r, _, _ in layout}
                    continue
            else:
                words, bits = eng.encode_wave(toks, seg_len)
            if self.verify:
                try:
                    back = eng.decode_wave(words, [len(t) for t in toks], seg_len, **kw)
                    failed |= {r for (r, _, _), a, b in zip(layout, toks, back) if a != b}
                except IntegrityError:
                    failed |= {r for r, _, _ in layout}
            waves.append(words)
            info_bits += bits
        return seg_len, waves, info_bits, failed

    # ------------------------------------------------------------ compress
    def compress(self, data: bytes) -> bytes:
        eng = self.engine
        runs = []  # (kind, original bytes, payload or token ids)
        for kind, b in C.scout(data, **self.scout_args):
            if kind == LLM:
                ids = eng.tokenize(b.decode("utf-8"))
                if ids and eng.detokenize(ids).encode("utf-8") == b:
                    runs.append((LLM, b, ids))
                    continue
            k, payload = C.pack_zstd_run(b)
            runs.append((k, b, payload))

        n_fallback = 0
        while True:
            seg_len, waves, info_bits, failed = self._encode_llm(runs)
            if not failed:
                break
            # Verification failed: those runs go to zstd and the layout is re-encoded.
            n_fallback += len(failed)
            for i in failed:
                k, payload = C.pack_zstd_run(runs[i][1])
                runs[i] = (k, runs[i][1], payload)

        out = bytearray(C.MAGIC)
        out.append((C.CARRY_VERSION if self.carry else C.PORTABLE_VERSION) if self.portable
                   else C.STACK_TEXT_VERSION)
        code = C.MODEL_CODES.get(self.model_id, 0)
        put_varint(out, code)
        if code == 0:
            mid = self.model_id.encode()
            put_varint(out, len(mid))
            out += mid
        if self.portable:
            out += struct.pack("<I", eng.fingerprint)
        else:
            out += struct.pack("<II", eng.fingerprint, eng.stack_hash)
            st = eng.stack.encode()
            put_varint(out, len(st))
            out += st
            out.append(FAMILY_CODES["eager" if eng.mode == "graph" else eng.mode])
            out.append(CDF_CODES[eng.cdf])
            put_varint(out, eng.attn_bucket)
        out.append(self.prec)
        put_varint(out, self.batch)
        put_varint(out, seg_len)
        if self.portable and self.carry:
            put_varint(out, self.carry)
        out.append(FLAG_VERIFIED if self.verify else 0)
        put_varint(out, len(runs))
        for kind, b, payload in runs:
            out.append(kind)
            put_varint(out, len(b))
            if kind == RAW:
                out += payload
            elif kind == ZSTD:
                put_varint(out, len(payload))
                out += payload
            else:
                put_varint(out, len(payload))
                out += struct.pack("<I", C.crc32(b))
        put_varint(out, len(waves))
        for words in waves:
            put_varint(out, len(words))
            out += words.astype("<u4").tobytes()

        n_tokens = sum(len(r[2]) for r in runs if r[0] == LLM)
        self.last_stats = {
            "runs": {k: sum(1 for r in runs if r[0] == v) for k, v in
                     (("llm", LLM), ("zstd", ZSTD), ("raw", RAW))},
            "llm_bytes": sum(len(r[1]) for r in runs if r[0] == LLM),
            "tokens": n_tokens, "seg_len": seg_len,
            "segments": len(self._segments([(0, len(r[2])) for r in runs if r[0] == LLM], seg_len)),
            "waves": len(waves),
            "llm_payload_bytes": 4 * sum(len(w) for w in waves),
            "info_bytes": round(info_bits / 8, 1),
            "verify_fallback_runs": n_fallback,
        }
        return bytes(out)

    # ------------------------------------------------------------ decompress
    def decompress(self, blob: bytes, allow_stack_mismatch=False) -> bytes:
        eng = self.engine
        h, rd = read_header(blob)
        if h["model"] != self.model_id:
            raise ValueError(f"archive needs model {h['model']}, codec has {self.model_id}")
        if h["portable"] != self.portable:
            raise ValueError(f"archive is {'portable (v4)' if h['portable'] else 'bf16 (v3)'}, codec is "
                             f"{'portable' if self.portable else 'bf16'} (codec.decompress() configures itself)")
        if h["bf16"]:
            want = {"mode family": h["family"], "cdf": h["cdf"], "attn_bucket": h["attn_bucket"]}
            have = {"mode family": "eager" if eng.mode == "graph" else eng.mode, "cdf": eng.cdf,
                    "attn_bucket": eng.attn_bucket}
            if want != have:
                raise ValueError(f"archive needs engine {want}, codec has {have} "
                                 "(or use codec.decompress(), which configures itself)")
        if h["fingerprint"] != eng.fingerprint:
            if self.portable:
                raise ValueError("portable fingerprint mismatch: archive was made with a different model "
                                 f"revision or integer spec (this codec: {eng.spec_string})")
            raise ValueError("model fingerprint mismatch: archive was made with a different model "
                             "revision, dtype, precision or engine variant (mode family, cdf, attn_bucket)")
        if h["bf16"] and h["stack_hash"] != eng.stack_hash and not allow_stack_mismatch:
            made = (f"made on: {h['stack']}" if h["stack"] else
                    f"made on a stack with crc {h['stack_hash']:08x} (a v3 archive records only the crc)")
            raise StackMismatchError(
                f"archive was made on a different software/hardware stack.\n  {made}\n  this machine: "
                f"{eng.stack}\nDecoding is only guaranteed on the encoder's stack: install those versions "
                "(and use that GPU model), or pass allow_stack_mismatch=True to try anyway (divergence is "
                "detected, never silent).")
        prec, B, seg_len = h["prec"], h["batch"], h["seg_len"]
        if prec != eng.prec or B != eng.batch:
            raise ValueError(f"archive needs prec={prec} batch={B}; codec has {eng.prec}/{eng.batch}")
        runs, offset = [], 0
        for _ in range(rd.varint()):
            kind, n = rd.u8(), rd.varint()
            if kind == RAW:
                runs.append((RAW, rd.take(n), n, offset))
            elif kind == ZSTD:
                runs.append((ZSTD, rd.take(rd.varint()), n, offset))
            elif kind == LLM:
                runs.append((LLM, rd.varint(), rd.u32(), n, offset))
            else:
                raise ValueError(f"bad run kind {kind}")
            offset += n
        token_counts = [(i, r[1]) for i, r in enumerate(runs) if r[0] == LLM]
        segs = self._segments(token_counts, seg_len)
        carry = h["carry"]
        plan = C.segment_waves(len(segs), B, carry)
        n_waves = rd.varint()
        if n_waves != len(plan):
            raise ValueError(f"archive has {n_waves} waves, layout needs {len(plan)}")
        seg_out = [None] * len(segs)
        for w, idx in enumerate(plan):
            n_words = rd.varint()
            words = np.frombuffer(rd.take(4 * n_words), dtype="<u4")
            layout = [segs[k] for k in idx]
            prefix = self._prefixes(idx, w, len(segs), lambda k: seg_out[k], carry)
            kw = {"prefix": prefix} if prefix else {}
            try:
                decoded = eng.decode_wave(words, [n for _, _, n in layout], seg_len, **kw)
            except IntegrityError as e:
                r, i, n = layout[e.lanes[0]]
                raise IntegrityError(e.lanes, where=f"wave {w}, run {r} (bytes from {runs[r][4]}), "
                                                    f"tokens {i}..{i + n}") from None
            for k, toks in zip(idx, decoded):
                seg_out[k] = toks
        ids = {i: [] for i, _ in token_counts}
        for (r, _, _), toks in zip(segs, seg_out):   # segments are in run order
            ids[r].extend(toks)

        import zstd
        out = bytearray()
        for i, r in enumerate(runs):
            if r[0] == RAW:
                out += r[1]
            elif r[0] == ZSTD:
                out += zstd.decompress(r[1])
            else:
                b = eng.detokenize(ids[i]).encode("utf-8")
                if C.crc32(b) != r[2] or len(b) != r[3]:
                    raise IntegrityError([], where=f"run {i} (bytes from {r[4]}): CRC mismatch")
                out += b
        return bytes(out)
