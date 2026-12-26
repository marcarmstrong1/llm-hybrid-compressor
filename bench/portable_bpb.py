"""Portable integer model (llm_compressor/portable): real code length and CPU/GPU bit-exactness.

  USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 .venv/bin/python bench/portable_bpb.py MODEL FILE NBYTES [--wbits 16]
      [--seg 1024] [--xcheck 128]

Prints the bits/byte of the integer model's frequency tables (prec 28, what rANS would spend, without
the per-segment flush), and with --xcheck T compares the GPU (int8-limb GEMMs) and CPU (fp64 GEMMs)
frequency tables on the first T tokens: they must be identical.
"""
import argparse
import hashlib
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hzip.gpu import claim_idle_gpu  # noqa: E402

claim_idle_gpu()
import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from llm_compressor.portable.model import IntLM  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("file"); ap.add_argument("nbytes", type=int)
ap.add_argument("--wbits", type=int, default=16)
ap.add_argument("--seg", type=int, default=1024)
ap.add_argument("--xcheck", type=int, default=0)
ap.add_argument("--check", action="store_true", help="assert every overflow bound")
ap.add_argument("--baseline", action="store_true", help="also the bf16 model's cross-entropy, same windows")
a = ap.parse_args()

data = open(a.file, "rb").read()[:a.nbytes]
tok = AutoTokenizer.from_pretrained(a.model)
ids = torch.tensor(tok(data.decode("utf-8", "ignore"))["input_ids"])
t0 = time.time()
gm = IntLM(a.model, wbits=a.wbits, device="cuda", check=a.check, max_pos=a.seg)
print(f"loaded+converted in {time.time() - t0:.1f}s", flush=True)

if a.xcheck:
    x = ids[: a.xcheck][None]
    fg = gm.freqs(gm.forward_logits(x)).cpu()
    del gm
    torch.cuda.empty_cache()
    cm = IntLM(a.model, wbits=a.wbits, device="cpu", check=a.check, max_pos=a.seg)
    t = time.time()
    fc = cm.freqs(cm.forward_logits(x))
    h = lambda f: hashlib.sha256(f.numpy().tobytes()).hexdigest()[:16]  # noqa: E731
    print(f"xcheck T={a.xcheck}: GPU {h(fg)}  CPU {h(fc)}  identical={torch.equal(fg, fc)}  "
          f"(CPU forward {time.time() - t:.1f}s)")
    sys.exit(0 if torch.equal(fg, fc) else 1)

if a.baseline:
    from transformers import AutoModelForCausalLM
    fm = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    fb = 0.0
    with torch.inference_mode():
        for i in range(0, len(ids) - 1, a.seg):
            x = ids[i: i + a.seg + 1].cuda()
            if len(x) < 2:
                break
            lg = fm(x[None, :-1]).logits.float()[0]
            fb += torch.nn.functional.cross_entropy(lg, x[1:], reduction="sum").item() / math.log(2)
    print(f"{a.model.split('/')[-1]} bf16 baseline: {fb / len(data):.4f} bpb (cross-entropy)", flush=True)
    del fm
    torch.cuda.empty_cache()

bits, n = 0.0, 0
t = time.time()
for i in range(0, len(ids) - 1, a.seg):
    x = ids[i: i + a.seg + 1]
    if len(x) < 2:
        break
    f = gm.freqs(gm.forward_logits(x[:-1][None]))[0]
    tgt = x[1:].to(f.device)
    p = f.gather(-1, tgt[:, None]).squeeze(-1).double()
    bits += float((28 - torch.log2(p)).sum())
    n += len(tgt)
dt = time.time() - t
print(f"{a.model.split('/')[-1]} int W{a.wbits}: {bits / len(data):.4f} bpb over {len(data)} bytes, "
      f"{n} tokens, {n / dt:.0f} tok/s (unoptimized)")
