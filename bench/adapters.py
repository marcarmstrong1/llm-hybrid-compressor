"""Codec adapters for the benchmark: a uniform bytes -> bytes interface."""
import lzma

import brotli
import zstd


class Codec:
    name = "?"
    uses_gpu = False

    def compress(self, data: bytes) -> bytes:
        raise NotImplementedError

    def decompress(self, blob: bytes) -> bytes:
        raise NotImplementedError

    def params(self) -> dict:
        return {}


class Zstd19(Codec):
    name = "zstd-19"

    def compress(self, data):
        return zstd.compress(data, 19)

    def decompress(self, blob):
        return zstd.decompress(blob)


class Xz9e(Codec):
    name = "xz-9e"

    def compress(self, data):
        return lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)

    def decompress(self, blob):
        return lzma.decompress(blob)


class Brotli11(Codec):
    name = "brotli-11"

    def compress(self, data):
        return brotli.compress(data, quality=11, lgwin=24)

    def decompress(self, blob):
        return brotli.decompress(blob)


class HybridV1(Codec):
    """The paper's code, unmodified (llm_compressor/). Its API is str -> bytes -> str."""
    name = "hybrid-v1"
    uses_gpu = True

    def __init__(self, model="meta-llama/Llama-3.1-8B-Instruct", threshold=3.0):
        from llm_compressor import HybridCompressor, OptimizedLLMCompressor
        self.model = model
        self.threshold = threshold
        self.engine = OptimizedLLMCompressor(model_name=model)
        self.hybrid = HybridCompressor(self.engine, threshold=threshold)

    def compress(self, data):
        blob, self.last_stats = self.hybrid.compress(data.decode("utf-8"))
        return blob

    def decompress(self, blob):
        return self.hybrid.decompress(blob).encode("utf-8")

    def params(self):
        return {"model": self.model, "threshold": self.threshold}


class HybridV2Adapter(Codec):
    """v2: lockstep batched LM + interleaved rANS (llm_compressor/v2). Already bytes -> bytes."""
    name = "hybrid-v2"
    uses_gpu = True

    def __init__(self, model="meta-llama/Llama-3.1-8B-Instruct", **kw):
        from llm_compressor.v2.codec import HybridV2
        self.codec = HybridV2(model_id=model, **kw)

    def compress(self, data):
        blob = self.codec.compress(data)
        self.last_stats = self.codec.last_stats
        return blob

    def decompress(self, blob):
        return self.codec.decompress(blob)

    def params(self):
        return self.codec.params()


class TsZip(Codec):
    """Fabrice Bellard's ts_zip (RWKV 169M, external binary), run as a subprocess on the claimed GPU.

    Set TSZIP_DIR to the unpacked release and, if no system CUDA 12 cuBLAS exists, TSZIP_LIB to a
    directory with libcublasLt.so (CUDA 12). Timings include ts_zip's own model load per call;
    `last_stats` also records the speed ts_zip itself reports.
    """
    name = "ts_zip"
    uses_gpu = True

    def __init__(self, **_ignored):
        import os
        self.dir = os.environ["TSZIP_DIR"]
        self.env = dict(os.environ)
        if os.environ.get("TSZIP_LIB"):
            self.env["LD_LIBRARY_PATH"] = os.environ["TSZIP_LIB"]
        self.last_stats = {}

    def _run(self, mode, data):
        import re
        import subprocess
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "in", Path(d) / "out"
            src.write_bytes(data)
            p = subprocess.run([f"{self.dir}/ts_zip", "--cuda", mode, str(src), str(dst)], env=self.env,
                               capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError(f"ts_zip {mode} failed: {p.stderr[-500:]}")
            m = re.search(r"speed=(\d+) bytes/s", p.stdout + p.stderr)
            self.last_stats[f"{mode}_reported_Bps"] = int(m.group(1)) if m else None
            return dst.read_bytes()

    def compress(self, data):
        return self._run("c", data)

    def decompress(self, blob):
        return self._run("d", blob)

    def params(self):
        return {"model": "RWKV-169M-v4-q8 (ts_zip 2024-03-02)"}


CPU_CODECS = {c.name: c for c in (Zstd19, Xz9e, Brotli11)}
GPU_CODECS = {HybridV1.name: HybridV1, HybridV2Adapter.name: HybridV2Adapter, TsZip.name: TsZip}
ALL_CODECS = {**CPU_CODECS, **GPU_CODECS}
