"""Profile hybrid-v1's per-token loop, stage by stage, on real text blocks.

    HF_HUB_OFFLINE=1 .venv-v1/bin/python bench/profile_v1.py [--file unseen/news_2025.txt]

Reports, per token: forward, GPU quantize+softmax, device->host + float64 cast, constriction
Categorical construction, encode. Also:
  * recompile cost: wall time of the first step of a block with a new length vs steady state;
  * prefill-vs-step mismatch: fraction of positions whose 3-decimal-rounded logits differ between a
    single prefill pass and the serial cached path (i.e. would break decoding if encode used prefill).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

from gpu import claim_idle_gpu  # noqa: E402

claim_idle_gpu()

import constriction  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import StaticCache  # noqa: E402

from llm_compressor import OptimizedLLMCompressor  # noqa: E402


def sync():
    torch.cuda.synchronize()


def profile_block(eng, token_ids, timers, first_step_times):
    model = eng.model
    cache = StaticCache(config=model.config, max_batch_size=1, max_cache_len=len(token_ids) + 32,
                        device="cuda", dtype=torch.float16)
    enc = constriction.stream.queue.RangeEncoder()
    step_logits = []
    with torch.no_grad():
        for i in range(len(token_ids) - 1):
            t0 = time.perf_counter()
            torch.compiler.cudagraph_mark_step_begin()
            out = model(torch.tensor([[token_ids[i]]], device="cuda"), past_key_values=cache,
                        cache_position=torch.tensor([i], device="cuda"), use_cache=True)
            logits = out.logits[0, -1, :]
            sync()
            t1 = time.perf_counter()
            q = torch.round(logits.float() * 1000) / 1000
            probs = torch.softmax(q, dim=-1)
            sync()
            t2 = time.perf_counter()
            p64 = np.ascontiguousarray(probs.cpu().numpy().astype(np.float64))
            t3 = time.perf_counter()
            model_ = constriction.stream.model.Categorical(p64, perfect=False)
            t4 = time.perf_counter()
            enc.encode(np.array([token_ids[i + 1]], dtype=np.int32), model_)
            t5 = time.perf_counter()
            step_logits.append(q.clone())
            if i == 0:
                first_step_times.append(t1 - t0)
            else:
                for k, dt in zip(("forward", "quant_softmax", "d2h_f64", "categorical", "encode"),
                                 (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4)):
                    timers[k].append(dt)
    return torch.stack(step_logits)


def prefill_logits(eng, token_ids):
    with torch.no_grad():
        # Uncompiled forward on the full block (what a fast "prefill encode" would compute).
        # The instance attribute `forward` is the compiled wrapper; call the class method directly.
        m = eng.model
        logits = type(m).forward(m, torch.tensor([token_ids[:-1]], device="cuda")).logits[0]
    return torch.round(logits.float() * 1000) / 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="unseen/news_2025.txt")
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    args = ap.parse_args()

    data = (ROOT / "data" / args.file).read_bytes()
    eng = OptimizedLLMCompressor(model_name=args.model)
    blocks = [data[i:i + 2048] for i in range(0, len(data), 2048)][: args.blocks]

    timers = {k: [] for k in ("forward", "quant_softmax", "d2h_f64", "categorical", "encode")}
    first_steps, mismatch, tokens = [], [], []
    for b in blocks:
        ids = eng.tokenizer.encode(b.decode("utf-8", errors="ignore"), add_special_tokens=False)
        tokens.append(len(ids))
        step = profile_block(eng, ids, timers, first_steps)
        pre = prefill_logits(eng, ids)
        diff_pos = (pre != step).any(dim=-1)
        argmax_diff = (pre.argmax(-1) != step.argmax(-1)).float().mean().item()
        mismatch.append({"positions_with_any_rounded_logit_diff": diff_pos.float().mean().item(),
                         "max_abs_logit_diff": (pre - step).abs().max().item(),
                         "argmax_diff_frac": argmax_diff})

    per_token_ms = {k: round(1000 * float(np.median(v)), 3) for k, v in timers.items()}
    total = sum(per_token_ms.values())
    report = {
        "model": args.model, "file": args.file, "tokens_per_block": tokens,
        "bytes_per_token": round(sum(len(b) for b in blocks) / sum(tokens), 3),
        "median_ms_per_token": per_token_ms, "total_ms_per_token": round(total, 3),
        "share": {k: f"{100 * v / total:.1f}%" for k, v in per_token_ms.items()},
        "implied_Bps": round(sum(len(b) for b in blocks) / sum(tokens) / (total / 1000), 1),
        "first_step_s_per_block": [round(x, 2) for x in first_steps],
        "prefill_vs_step": mismatch,
    }
    print(json.dumps(report, indent=1))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "profile_v1.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
