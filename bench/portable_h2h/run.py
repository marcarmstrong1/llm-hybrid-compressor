"""Head-to-head: compress + decompress each file with each tool through its CLI; wall time, size, byte check.

usage: H2H_TOOLS=DIR python bench/portable_h2h/run.py TOOL FILE... > results.jsonl
  TOOL in hzip-portable, hzip-portable-fast, taco, tn (TurboNacrith), tn1 (tn --streams 1)
  DIR holds the built tools: DIR/taco (with tools/data/out/gpt2.hsm), DIR/TurboNacrith, DIR/tnmodel.
  Build steps: bench/portable_h2h/README.md. Outputs go to H2H_OUT (default /tmp/hzip_h2h).
Claims an idle GPU with hzip's guard first; the third-party tools get that GPU only. Wall times are per
CLI call, so they include each tool's start-up (model load).
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from hzip.gpu import claim_idle_gpu  # noqa: E402

TP = Path(os.environ.get("H2H_TOOLS", "thirdparty")).resolve()
OUT = Path(os.environ.get("H2H_OUT", "/tmp/hzip_h2h"))
OUT.mkdir(parents=True, exist_ok=True)
tool, files = sys.argv[1], sys.argv[2:]
from hzip.gpu import NoIdleGPU, gpu_status  # noqa: E402


def wait_claim(all_idle):
    """Claim an idle GPU, waiting (never touching a busy one). all_idle: also wait until every GPU is idle
    (TurboNacrith picks its Vulkan device by an index whose CUDA mapping we find by a probe)."""
    while True:
        try:
            if all_idle and not all(x["idle"] for x in gpu_status()):
                raise NoIdleGPU("not all idle")
            return claim_idle_gpu()
        except NoIdleGPU:
            print("waiting for idle GPU(s)...", file=sys.stderr, flush=True)
            time.sleep(120)


g = wait_claim(tool in ("tn", "tn1"))
idx = g["index"]
env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(idx), HF_HUB_OFFLINE="1",
           TACO_MODEL=str(TP / "taco/tools/data/out/gpt2.hsm"), TURBONACRITH_MODEL_DIR=str(TP / "tnmodel"))
TN_DEV = None


def tn_probe():
    """Which CUDA index is Vulkan gpu#0? Run a tiny tn job on gpu#0 (both GPUs idle) and ask nvidia-smi."""
    t = str(TP / "TurboNacrith/target/release/tn")
    probe = OUT / "probe.txt"
    probe.write_bytes((REPO / "news_2025.txt").read_bytes() * 4)
    pr = subprocess.Popen([t, "compress", str(probe), "-o", str(OUT / "probe.tnc"), "--device", "gpu#0"],
                          env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    uuids = {u: int(i) for i, u in (l.split(", ") for l in subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True).stdout.split("\n") if l)}
    found = None
    for _ in range(60):
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout
        for l in out.splitlines():
            pid, u = l.split(", ")
            if int(pid) == pr.pid:
                found = uuids[u]
        if found is not None or pr.poll() is not None:
            break
        time.sleep(0.5)
    pr.wait()
    return found


if tool in ("tn", "tn1"):
    m0 = tn_probe()
    if m0 is None:
        raise SystemExit("could not map Vulkan gpu#0 to a CUDA index")
    TN_DEV = "gpu#0" if m0 == idx else "gpu#1"
    print(f"Vulkan gpu#0 = CUDA {m0}; using {TN_DEV} for CUDA {idx}", file=sys.stderr, flush=True)
HZ = os.environ.get("H2H_HZIP", "hzip")


def cmds(src, comp, back):
    if tool.startswith("hzip"):
        p = tool.split("-", 1)[1]
        return [HZ, "-q", "compress", src, "-p", p, "-o", comp, "-f"], [HZ, "-q", "decompress", comp, "-o", back, "-f"]
    if tool == "taco":
        t = str(TP / "taco/target/release/taco")
        return ([t, "fold", src, "-o", comp, "--profile", "text", "--backend", "cuda"],
                [t, "unfold", comp, "-o", back, "--backend", "cuda"])
    if tool in ("tn", "tn1"):
        t = str(TP / "TurboNacrith/target/release/tn")
        extra = ["--streams", "1"] if tool == "tn1" else []
        return ([t, "compress", src, "-o", comp, "--device", TN_DEV, *extra],
                [t, "decompress", comp, "-o", back, "--device", TN_DEV])
    raise SystemExit(f"unknown tool {tool}")


def run(cmd):
    t = time.perf_counter()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return dt, r.stderr[-400:] + r.stdout[-400:]


for f in files:
    src = str(Path(f).resolve())
    name = Path(f).name
    comp = str(OUT / f"{name}.{tool}")
    back = str(OUT / f"{name}.{tool}.back")
    for p in (comp, back):
        if os.path.exists(p):
            os.remove(p)
    c, d = cmds(src, comp, back)
    rec = dict(tool=tool, file=name, gpu=idx)
    try:
        tc, _ = run(c)
        if os.path.isdir(back):
            raise RuntimeError("output is a directory")
        td, _ = run(d)
        if os.path.isdir(back):  # some tools extract into a folder
            back = str(next(Path(back).rglob(name)))
        n_in, n_out = os.path.getsize(src), os.path.getsize(comp)
        ok = Path(back).read_bytes() == Path(src).read_bytes()
        rec.update(bytes_in=n_in, bytes_out=n_out, bpb=round(8 * n_out / n_in, 4), comp_s=round(tc, 1),
                   decomp_s=round(td, 1), comp_kbs=round(n_in / tc / 1e3, 1), decomp_kbs=round(n_in / td / 1e3, 1),
                   ok=ok, sha=hashlib.sha256(Path(comp).read_bytes()).hexdigest()[:12])
    except Exception as e:
        rec["error"] = str(e)[:1500]
    print(json.dumps(rec), flush=True)
