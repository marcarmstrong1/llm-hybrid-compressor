"""Cross-process determinism check: compress in one process, decompress in a fresh one.

    python bench/xproc_check.py compress   FILE ARCHIVE [codec kwargs as k=v ...]
    python bench/xproc_check.py decompress ARCHIVE FILE [codec kwargs ...]   # exits 1 on mismatch
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gpu import claim_idle_gpu  # noqa: E402

claim_idle_gpu()
from llm_compressor.v2.codec import HybridV2  # noqa: E402

mode, a, b, *kv = sys.argv[1:]
kw = {}
for item in kv:
    k, v = item.split("=", 1)
    kw[k] = int(v) if v.isdigit() else v
codec = HybridV2(**kw)
t0 = time.perf_counter()
if mode == "compress":
    Path(b).write_bytes(codec.compress(Path(a).read_bytes()))
    print(f"compressed {a} -> {b} in {time.perf_counter() - t0:.1f}s; {codec.last_stats}")
else:
    restored = codec.decompress(Path(a).read_bytes())
    ok = restored == Path(b).read_bytes()
    print(f"decompressed in {time.perf_counter() - t0:.1f}s; byte-exact: {ok}")
    sys.exit(0 if ok else 1)
