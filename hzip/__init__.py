"""hzip: lossless compression with a language model (Hybrid-LLM v2).

    import hzip
    blob = hzip.compress(data)                      # default preset "portable"; bytes -> .hz bytes
    assert hzip.decompress(blob) == data            # configures itself from the archive

    hzip.compress_file("in.txt", "in.txt.hz"); hzip.decompress_file("in.txt.hz", "out.txt")

Portable archives (presets "portable", "portable-fast") decode bit-exactly on any CPU or GPU. The
bf16 presets ("fast", "balanced", "max") decode on the stack that made them (GPU model, torch, CUDA,
transformers, triton; recorded in the archive). A mismatch is reported (StackMismatchError) and any
divergence is detected (IntegrityError); wrong bytes are never returned. GPUs are used only when idle
(see hzip.gpu).
"""
import io
import os

from . import stream
from .presets import DEFAULT, PRESETS

__version__ = "0.4.1"
__all__ = ["compress", "decompress", "compress_file", "decompress_file", "PRESETS", "get_codec",
           "ModelAccessError"]

_CODECS = {}
_DECODE_OVERRIDES = {}  # e.g. {"device": "cpu"} to force CPU decoding of portable archives (tests, CLI)
_CPU_FALLBACK = []  # non-empty once a portable codec fell back to the CPU in this process


def _quiet():
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def _decode_key(cfg):
    """Settings a decoder must match: codecs that agree on these can share one loaded model."""
    if cfg.get("portable"):
        return (cfg["model_id"], cfg.get("batch", 64), cfg.get("prec", 28), "portable", cfg.get("wbits", 16),
                cfg.get("device", "cuda"))
    mode = "graph" if cfg.get("mode", "eager") in ("eager", "graph") else cfg["mode"]
    return (cfg["model_id"], cfg.get("batch", 64), cfg.get("prec", 28), mode, cfg.get("cdf", "torch"),
            cfg.get("attn_bucket", 0))


class ModelAccessError(RuntimeError):
    """The model could not be downloaded: gated on the Hub (license not accepted / not logged in) or
    missing from the local cache while offline."""


def _model_access_error(e, model_id):
    """A ModelAccessError with instructions if `e` is a gated-repo or offline-cache failure, else None."""
    chain, x = [], e
    while x is not None and len(chain) < 8:
        chain.append(x)
        x = x.__cause__ or x.__context__
    names = {type(x).__name__ for x in chain}
    text = " ".join(str(x) for x in chain).lower()
    hub = f"https://huggingface.co/{model_id}"
    if "GatedRepoError" in names or "gated repo" in text or "401 client error" in text:
        return ModelAccessError(
            f"{model_id} is a gated model. To use it once: open {hub}, accept the license, then run "
            "`hf auth login` (or set HF_TOKEN). Or pick a preset that needs no login: "
            "`-p portable-fast` (Qwen2.5-0.5B, any CPU or GPU) or `-p fast`.")
    if "LocalEntryNotFoundError" in names or ("offline" in text and "cache" in text):
        return ModelAccessError(
            f"{model_id} is not in the local Hugging Face cache and could not be downloaded (no connection, "
            "or HF_HUB_OFFLINE=1 is set). Run once with a connection to cache it.")
    return None


def get_codec(preset=DEFAULT, **overrides):
    """A cached HybridV2 for a preset (plus overrides). Claims an idle GPU on first use.

    Portable codecs run on the CPU when no GPU is idle (or with device="cpu"): same archive bytes, but
    much slower. The bf16 presets need a GPU."""
    from .gpu import NoIdleGPU, claim_idle_gpu
    _quiet()
    cfg = dict(PRESETS[preset], **overrides) if preset else dict(overrides)
    if cfg.get("portable") and _CPU_FALLBACK and "device" not in cfg:
        cfg["device"] = "cpu"  # already fell back once in this process: don't re-probe per frame
    if cfg.get("device") != "cpu":
        try:
            claim_idle_gpu()
        except NoIdleGPU:
            if not cfg.get("portable"):
                raise
            import sys
            print("hzip: no idle GPU; running the portable engine on the CPU. Same archive bytes, but slow "
                  "(roughly 100-200 bytes/s): fine for small files and for reading archives back.",
                  file=sys.stderr)
            cfg["device"] = "cpu"
            _CPU_FALLBACK.append(True)
    key = _decode_key(cfg)
    if key not in _CODECS:
        _CODECS.clear()  # one model resident at a time
        from transformers.utils import logging as hf_logging
        hf_logging.disable_progress_bar()
        from llm_compressor.v2.codec import HybridV2
        try:
            _CODECS[key] = HybridV2(**{k: v for k, v in cfg.items() if k != "verify"})
        except Exception as e:
            err = _model_access_error(e, cfg["model_id"])
            if err is None:
                raise
            raise err from e
    codec = _CODECS[key]
    for k in ("max_seg_len", "seg_len"):
        if k in cfg:
            setattr(codec, k, cfg[k])
    if preset is not None or "carry" in cfg:   # compress settings (decoding reads carry from the header)
        codec.carry = int(cfg.get("carry", 0))
    return codec


def _codec_for_blob(blob):
    from llm_compressor.v2.codec import read_header
    from llm_compressor.v2.codec import _engine_desc
    h, _ = read_header(blob)
    if h["version"] < 3:
        raise ValueError("version-2 containers do not record engine settings; use HybridV2 directly")
    return get_codec(None, **_engine_desc(h), **_DECODE_OVERRIDES)


def _compress_frame(codec, verify):
    def fn(data):
        codec.verify = verify
        try:
            return codec.compress(data)
        finally:
            codec.verify = False
    return fn


def _decompress_frame(allow_stack_mismatch):
    def fn(blob):
        return _codec_for_blob(blob).decompress(blob, allow_stack_mismatch=allow_stack_mismatch)
    return fn


def compress_stream(fin, fout, preset=DEFAULT, verify=False, frame_bytes=stream.DEFAULT_FRAME_BYTES,
                    on_frame=None, **overrides):
    """Compress file object fin to fout in independent frames. Returns (bytes in, bytes out)."""
    codec = get_codec(preset, **overrides)
    return stream.write_stream(stream.iter_frames(fin, frame_bytes), fout, _compress_frame(codec, verify),
                               on_frame=on_frame)


def decompress_stream(fin, fout, allow_stack_mismatch=False, on_frame=None):
    """Decompress an .hz stream (or a bare v3 container) from fin to fout. Returns bytes written."""
    head = fin.read(4)
    if stream.is_stream(head):
        return stream.read_stream(_Prepend(head, fin), _decompress_frame(allow_stack_mismatch), fout,
                                  on_frame=on_frame)
    blob = head + fin.read()
    data = _decompress_frame(allow_stack_mismatch)(blob)
    fout.write(data)
    return len(data)


class _Prepend:
    """A file-like reader that yields `head` before the rest of `f`."""

    def __init__(self, head, f):
        self.head, self.f = head, f

    def read(self, n=-1):
        if not self.head:
            return self.f.read(n)
        if n < 0:
            out, self.head = self.head + self.f.read(), b""
            return out
        out, self.head = self.head[:n], self.head[n:]
        if len(out) < n:
            out += self.f.read(n - len(out))
        return out


def compress(data: bytes, preset=DEFAULT, verify=False, **overrides) -> bytes:
    out = io.BytesIO()
    compress_stream(io.BytesIO(data), out, preset=preset, verify=verify, **overrides)
    return out.getvalue()


def decompress(blob: bytes, allow_stack_mismatch=False) -> bytes:
    out = io.BytesIO()
    decompress_stream(io.BytesIO(blob), out, allow_stack_mismatch=allow_stack_mismatch)
    return out.getvalue()


def compress_file(src, dst, **kw):
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        return compress_stream(fin, fout, **kw)


def decompress_file(src, dst, **kw):
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        return decompress_stream(fin, fout, **kw)
