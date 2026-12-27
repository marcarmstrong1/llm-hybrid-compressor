"""Pick an idle GPU, or refuse to run.

Policy: use a GPU only if it is idle; if it is in use, leave it alone. "Idle" means no compute
processes, < 1 GiB memory used and < 10% utilization. Set HZIP_IGNORE_GPU_GUARD=1 to skip the check
(for example on a dedicated machine), or CUDA_VISIBLE_DEVICES plus that flag to pick a GPU yourself.

Call `claim_idle_gpu()` *before* importing torch. It sets CUDA_VISIBLE_DEVICES to the chosen GPU.
Does not import torch.
"""
import os
import subprocess
import sys

class NoIdleGPU(RuntimeError):
    """Every GPU is in use by another process (or there is none)."""


MAX_MEM_MIB = 1024
MAX_UTIL_PCT = 10


def _query(args):
    """nvidia-smi rows; [] when there is no NVIDIA driver (no nvidia-smi, or it fails)."""
    try:
        out = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
    except (FileNotFoundError, PermissionError, subprocess.CalledProcessError):
        return []
    return [[c.strip() for c in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def gpu_status():
    gpus = _query(["--query-gpu=index,uuid,name,memory.used,utilization.gpu"])
    busy_uuids = {row[0] for row in _query(["--query-compute-apps=gpu_uuid"])}
    status = []
    for idx, uuid, name, mem, util in gpus:
        has_proc = uuid in busy_uuids
        idle = not has_proc and int(mem) < MAX_MEM_MIB and int(util) < MAX_UTIL_PCT
        status.append({"index": int(idx), "name": name, "mem_mib": int(mem), "util": int(util),
                       "has_proc": has_proc, "idle": idle})
    return status


_CLAIMED = None


def claim_idle_gpu(prefer=None, samples=5, interval_s=2.0):  # noqa: C901
    """Return the index of an idle GPU and pin CUDA_VISIBLE_DEVICES to it, or exit with a message.

    Utilization is a trailing average, so a GPU we just finished using can read "busy" for a few
    seconds. Sample several times; a GPU counts as idle if any sample is idle *and* no sample shows
    another process or significant memory.
    """
    global _CLAIMED
    if os.environ.get("HZIP_IGNORE_GPU_GUARD") == "1":
        return {"index": None, "name": "unchecked", "idle": None}
    if _CLAIMED is not None:
        # Already claimed by this process (whose own CUDA context now makes that GPU look busy).
        return _CLAIMED
    inherited = os.environ.get("HZ_GPU_CLAIMED")
    if inherited is not None:
        # A parent process claimed this GPU and we are its child (only a successful claim sets this).
        idx = int(inherited)
        g = next(g for g in gpu_status() if g["index"] == idx)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(idx)
        _CLAIMED = g
        return g
    import time
    if not gpu_status():
        raise NoIdleGPU("No NVIDIA GPU found (nvidia-smi is missing or reports no devices).")
    status = None
    for i in range(samples):
        cur = gpu_status()
        if status is None:
            status = cur
        else:
            for g, c in zip(status, cur):
                # Processes and memory are never waived; only trailing utilization gets a grace period.
                hard_busy = g["has_proc"] or c["has_proc"] or max(g["mem_mib"], c["mem_mib"]) >= MAX_MEM_MIB
                g["idle"] = (g["idle"] or c["idle"]) and not hard_busy
                g.update(mem_mib=max(g["mem_mib"], c["mem_mib"]), util=c["util"],
                         has_proc=g["has_proc"] or c["has_proc"])
        if any(g["idle"] for g in status):
            break
        time.sleep(interval_s)
    idle = [g for g in status if g["idle"]]
    if prefer is not None:
        idle = [g for g in idle if g["index"] == prefer]
    if not idle:
        for g in status:
            print(f"GPU {g['index']} ({g['name']}): {g['mem_mib']} MiB, {g['util']}% -> "
                  f"{'idle' if g['idle'] else 'IN USE'}", file=sys.stderr)
        raise NoIdleGPU("No idle GPU; leaving the machine alone.")
    g = idle[0]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(g["index"])
    os.environ["HZ_GPU_CLAIMED"] = str(g["index"])  # inherited by our child processes
    _CLAIMED = g
    print(f"[gpu] using GPU {g['index']} ({g['name']})", file=sys.stderr)
    return g


if __name__ == "__main__":
    for g in gpu_status():
        print(g)
