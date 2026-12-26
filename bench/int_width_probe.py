# Usage: USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 .venv/bin/python bench/int_width_probe.py MODEL FILE NBYTES
"""Which integer widths give bf16-level BPC? Fake-quant sweep over activation bits (A), Q/K/V bits
and weight bits (W), softmax probabilities on a 2^-16 grid. All quantization is symmetric:
per output channel for weights, per token for activations, per token and head for Q/K/V."""
import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import w8a8_probe as wp
import int_attn_probe as ia   # registers the "qattn" attention function
import torch, torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

class QLin(nn.Module):
    def __init__(self, lin, wb, ab):
        super().__init__()
        # fp32 so 12/16-bit grids are not rounded back to bf16's 8-bit mantissa
        self.w = nn.Parameter(wp.q_sym(lin.weight.data.float(), 1, wb), requires_grad=False)
        self.b = None if lin.bias is None else nn.Parameter(lin.bias.data.float(), requires_grad=False)
        self.ab = ab
    def forward(self, x):
        dt = x.dtype
        return nn.functional.linear(wp.q_sym(x.float(), -1, self.ab), self.w, self.b).to(dt)

def swap(m, wb, ab):
    for _, mod in list(m.named_modules()):
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, nn.Linear):
                setattr(mod, cn, QLin(ch, wb, ab))

if __name__ == "__main__":
    mid, path, nb = sys.argv[1], sys.argv[2], int(sys.argv[3])
    data = open(path, "rb").read()[:nb]
    tok = AutoTokenizer.from_pretrained(mid); ids = torch.tensor(tok(data.decode("utf-8", "ignore"))["input_ids"])
    orig_q = wp.q_sym
    for wb, ab, qb in [(8, 8, 8), (8, 16, 8), (8, 16, 16), (8, 12, 12), (16, 16, 16)]:
        ia.PBITS["v"] = 16
        # Q/K/V width: q_sym inside qattn uses its default bits, so rebind that default.
        ia.wp.q_sym = (lambda x, dim, bits=qb: orig_q(x, dim, bits))
        m = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="qattn").eval()
        ia.wp.q_sym = orig_q
        swap(m, wb, ab)
        ia.wp.q_sym = (lambda x, dim, bits=qb: orig_q(x, dim, bits))
        r = wp.bpb(m, ids, len(data))
        ia.wp.q_sym = orig_q
        print(f"{mid.split('/')[-1]:16s} W{wb} A{ab} QKV{qb} P16  {r:.4f} bpb", flush=True)
        del m; torch.cuda.empty_cache()
