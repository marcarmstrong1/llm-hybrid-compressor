"""Shim: the idle-GPU guard lives in `hzip.gpu`. Bench scripts exit (rather than raise) if no GPU is idle."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hzip import gpu as _g  # noqa: E402

gpu_status = _g.gpu_status
NoIdleGPU = _g.NoIdleGPU


def claim_idle_gpu(*a, **kw):
    try:
        return _g.claim_idle_gpu(*a, **kw)
    except _g.NoIdleGPU as e:
        sys.exit(str(e))
