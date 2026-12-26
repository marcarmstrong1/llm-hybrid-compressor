"""Hybrid-LLM v2 codec: bytes -> bytes, lossless, same-machine deterministic."""
import math
import struct

import numpy as np

from . import container as C
from .container import LLM, RAW, ZSTD, Reader, put_varint


def auto_seg_len(n_tokens, batch, lo=256, hi=2048, multiple=64):
    """Longest segments that still fill one wave, clamped to [lo, hi]. Longer = better BPC, fewer lanes."""
    want = math.ceil(n_tokens / batch) if n_tokens else lo
    return int(min(hi, max(lo, multiple * math.ceil(want / multiple))))


class HybridV2:
    def __init__(self, model_id="meta-llama/Llama-3.1-8B-Instruct", batch=64, seg_len="auto",
                 max_seg_len=2048, prec=28, device="cuda", dtype=None, mode="eager", attn_bucket=0, cdf="torch",
                 scout_block=2048, scout_lo=1.05, scout_hi=3.0):
        import torch

        from .engine import LockstepLM
        self.engine = LockstepLM(model_id, batch=batch, device=device,
                                 dtype=dtype or torch.bfloat16, prec=prec, mode=mode, attn_bucket=attn_bucket, cdf=cdf)
        self.model_id = model_id
        self.batch = batch
        self.seg_len = seg_len
        self.max_seg_len = max_seg_len
        self.prec = prec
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

    def params(self):
        return {"model": self.model_id, "batch": self.batch, "seg_len": self.seg_len,
                "max_seg_len": self.max_seg_len,
                "prec": self.prec, "mode": self.engine.mode,
                "attn_bucket": self.engine.attn_bucket, "cdf": self.engine.cdf}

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

        token_counts = [(i, len(r[2])) for i, r in enumerate(runs) if r[0] == LLM]
        n_tokens = sum(n for _, n in token_counts)
        cap = min(self.max_seg_len, self.engine.max_seg_len or self.max_seg_len)
        seg_len = (auto_seg_len(n_tokens, self.batch, hi=cap)
                   if self.seg_len == "auto" else int(self.seg_len))
        segs = self._segments(token_counts, seg_len)
        B = self.batch
        waves, info_bits = [], 0.0
        for w in range(0, len(segs), B):
            toks = [runs[r][2][i:i + n] for r, i, n in segs[w:w + B]]
            words, bits = eng.encode_wave(toks, seg_len)
            waves.append(words)
            info_bits += bits

        out = bytearray(C.MAGIC)
        out.append(C.VERSION)
        code = C.MODEL_CODES.get(self.model_id, 0)
        put_varint(out, code)
        if code == 0:
            mid = self.model_id.encode()
            put_varint(out, len(mid))
            out += mid
        out += struct.pack("<I", eng.fingerprint)
        out.append(self.prec)
        put_varint(out, B)
        put_varint(out, seg_len)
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

        self.last_stats = {
            "runs": {k: sum(1 for r in runs if r[0] == v) for k, v in
                     (("llm", LLM), ("zstd", ZSTD), ("raw", RAW))},
            "llm_bytes": sum(len(r[1]) for r in runs if r[0] == LLM),
            "tokens": n_tokens, "seg_len": seg_len, "segments": len(segs), "waves": len(waves),
            "llm_payload_bytes": 4 * sum(len(w) for w in waves),
            "info_bytes": round(info_bits / 8, 1),
        }
        return bytes(out)

    # ------------------------------------------------------------ decompress
    def decompress(self, blob: bytes) -> bytes:
        eng = self.engine
        rd = Reader(blob)
        if rd.take(2) != C.MAGIC:
            raise ValueError("not a Hybrid-LLM v2 archive")
        ver = rd.u8()
        if ver != C.VERSION:
            raise ValueError(f"unsupported archive version {ver}")
        code = rd.varint()
        model_id = C.MODEL_REGISTRY[code] if code else rd.take(rd.varint()).decode()
        if model_id != self.model_id:
            raise ValueError(f"archive needs model {model_id}, codec has {self.model_id}")
        if rd.u32() != eng.fingerprint:
            raise ValueError("model fingerprint mismatch: archive was made with a different model revision, dtype, precision or engine variant (mode family, cdf, attn_bucket)")
        prec, B, seg_len = rd.u8(), rd.varint(), rd.varint()
        if prec != eng.prec or B != eng.batch:
            raise ValueError(f"archive needs prec={prec} batch={B}; codec has {eng.prec}/{eng.batch}")
        runs = []
        for _ in range(rd.varint()):
            kind, n = rd.u8(), rd.varint()
            if kind == RAW:
                runs.append((RAW, rd.take(n)))
            elif kind == ZSTD:
                runs.append((ZSTD, rd.take(rd.varint()), n))
            elif kind == LLM:
                runs.append((LLM, rd.varint(), rd.u32(), n))
            else:
                raise ValueError(f"bad run kind {kind}")
        token_counts = [(i, r[1]) for i, r in enumerate(runs) if r[0] == LLM]
        segs = self._segments(token_counts, seg_len)
        n_waves = rd.varint()
        ids = {i: [] for i, _ in token_counts}
        for w in range(n_waves):
            n_words = rd.varint()
            words = np.frombuffer(rd.take(4 * n_words), dtype="<u4")
            layout = segs[w * B:(w + 1) * B]
            decoded = eng.decode_wave(words, [n for _, _, n in layout], seg_len)
            for (r, _, _), toks in zip(layout, decoded):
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
                    raise ValueError(f"CRC mismatch in run {i}: decoder diverged from encoder")
                out += b
        return bytes(out)
