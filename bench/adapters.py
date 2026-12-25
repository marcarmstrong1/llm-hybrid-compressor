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


CPU_CODECS = {c.name: c for c in (Zstd19, Xz9e, Brotli11)}
GPU_CODECS = {HybridV1.name: HybridV1, HybridV2Adapter.name: HybridV2Adapter}
ALL_CODECS = {**CPU_CODECS, **GPU_CODECS}
