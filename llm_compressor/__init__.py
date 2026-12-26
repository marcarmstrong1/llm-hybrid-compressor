# The v1 (paper) classes are imported lazily so that `llm_compressor.v2` (and `hzip`) do not pull in
# v1's dependencies (constriction, the transformers 4.x StaticCache API).
_V1 = {"OptimizedLLMCompressor": ".core", "HybridCompressor": ".hybrid"}


def __getattr__(name):
    if name in _V1:
        import importlib
        return getattr(importlib.import_module(_V1[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = list(_V1)
