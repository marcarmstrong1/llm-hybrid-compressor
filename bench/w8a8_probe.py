# Usage: USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 .venv/bin/python bench/w8a8_probe.py MODEL FILE NBYTES
"""How much BPC does integer-friendly quantization cost? Fake-quant (simulated in float) of every
nn.Linear: int8 per-output-channel weights, int8 per-token dynamic activations (symmetric).
Also W8 only. Measures bits/byte of next-token cross-entropy over seg_len windows."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from hzip.gpu import claim_idle_gpu; claim_idle_gpu()
import math, torch, torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

def q_sym(x, dim, bits=8):
    m = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8)
    s = m / (2 ** (bits - 1) - 1)
    return (x / s).round().clamp(-(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1) * s

class QLinear(nn.Module):
    def __init__(self, lin, act_bits):
        super().__init__()
        self.w = nn.Parameter(q_sym(lin.weight.data.float(), 1).to(lin.weight.dtype), requires_grad=False)
        self.b = lin.bias; self.act_bits = act_bits
    def forward(self, x):
        if self.act_bits:
            x = q_sym(x.float(), -1, self.act_bits).to(x.dtype)
        return nn.functional.linear(x, self.w, self.b)

def swap(model, act_bits, skip_head):
    for name, mod in list(model.named_modules()):
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, nn.Linear) and not (skip_head and cn == "lm_head"):
                setattr(mod, cn, QLinear(ch, act_bits))

@torch.inference_mode()
def bpb(model, ids, nbytes, seg=1024):
    tot = 0.0
    for i in range(0, len(ids) - 1, seg):
        x = ids[i:i + seg + 1].unsqueeze(0).cuda()
        if x.shape[1] < 2: break
        lg = model(x[:, :-1]).logits.float()
        tot += nn.functional.cross_entropy(lg[0], x[0, 1:], reduction="sum").item()
    return tot / math.log(2) / nbytes

if __name__ == "__main__":
    mid, path, nb = sys.argv[1], sys.argv[2], int(sys.argv[3])
    data = open(path, "rb").read()[:nb]
    tok = AutoTokenizer.from_pretrained(mid); ids = torch.tensor(tok(data.decode("utf-8", "ignore"))["input_ids"])
    for cfg in ["bf16", "W8", "W8A8", "W8A8+head8"]:
        m = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
        if cfg == "W8": swap(m, 0, False)
        if cfg == "W8A8": swap(m, 8, True)
        if cfg == "W8A8+head8": swap(m, 8, False)
        print(f"{mid.split('/')[-1]:16s} {cfg:11s} {bpb(m, ids, len(data)):.4f} bpb", flush=True)
        del m; torch.cuda.empty_cache()
