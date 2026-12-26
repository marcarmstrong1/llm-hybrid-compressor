# Usage: USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 .venv/bin/python bench/int_attn_probe.py MODEL FILE NBYTES
"""Adds integer-style attention to the W8A8 probe: Q,K,V int8 (per token, per head), softmax
probabilities on a 2^-P grid, P = 8 / 12 / 16 bits. Everything else as W8A8+head8."""
import sys, math
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import w8a8_probe as wp   # reuses claim_idle_gpu (already done on import), q_sym, swap, bpb
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface

PBITS = {"v": 16}
def qattn(module, q, k, v, attention_mask, dropout=0.0, scaling=None, **kw):
    q, k, v = (wp.q_sym(t.float(), -1) for t in (q, k, v))
    rep = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(rep, 1); v = v.repeat_interleave(rep, 1)
    s = (q @ k.transpose(-1, -2)) * (scaling or 1 / math.sqrt(q.shape[-1]))
    L = s.shape[-1]
    mask = torch.ones(s.shape[-2], L, dtype=torch.bool, device=s.device).tril(L - s.shape[-2])
    s = s.masked_fill(~mask, float("-inf"))
    p = torch.softmax(s, -1)
    g = 2 ** PBITS["v"] - 1
    p = (p * g).round() / g        # fixed-point probabilities (row sums need not be exact 1)
    o = p @ v
    return o.transpose(1, 2).to(torch.bfloat16).contiguous(), None
AttentionInterface.register("qattn", qattn)

if __name__ == "__main__":
    mid, path, nb = sys.argv[1], sys.argv[2], int(sys.argv[3])
    data = open(path, "rb").read()[:nb]
    tok = AutoTokenizer.from_pretrained(mid); ids = torch.tensor(tok(data.decode("utf-8", "ignore"))["input_ids"])
    for pb in (16, 12, 8):
        PBITS["v"] = pb
        m = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda", attn_implementation="qattn").eval()
        wp.swap(m, 8, False)
        print(f"{mid.split('/')[-1]:16s} W8A8+head8+QKV8+P{pb:<3d} {wp.bpb(m, ids, len(data)):.4f} bpb", flush=True)
        del m; torch.cuda.empty_cache()
