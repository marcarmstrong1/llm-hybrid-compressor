# tasks.md: Hybrid-LLM v2 ("make it usable")

Baseline: about 100 B/s, both directions, Llama-3-8B, batch 1.
Goal: at least 10 KB/s decompress (100x) and at least 1 MB/s compress, with BPC on unseen news ≤ about 0.9
(paper: 0.75).
Stretch: around ts_zip territory (a small model at roughly MB/s on one GPU). Verify its numbers before
quoting them.

## Where the time goes today (measured 2026-12-25, `bench/profile_v1.py`)

Llama-3.1-8B-Instruct, FP16, RTX 6000 Ada, batch 1, news_2025.txt (4.84 bytes/token):

| stage (per token, median) | ms | share |
|---|---:|---:|
| forward pass | 19.47 | 97.6% |
| constriction `Categorical` build | 0.27 | 1.4% |
| quantize + softmax (GPU) | 0.10 | 0.5% |
| device-to-host copy + float64 cast | 0.10 | 0.5% |
| encode | 0.01 | 0.0% |

- **The forward pass is everything.** 19.5 ms is about the time it takes to read 16 GB of FP16 weights
  from GPU memory, so batch 1 is already at the memory-bandwidth limit. Only batching or a smaller
  model can help.
- **Host-side work** (about 0.5 ms per token) is negligible today. Once batching makes the forward pass
  cheap per token, it becomes the bottleneck, so moving the CDF to the GPU is still a Phase 1 item.
- **Recompiles:** the first step of a block with a new length costs about 5 s until dynamo switches to
  dynamic shapes, on top of about 50–120 s of initial `torch.compile`.
- **Prefill vs step:** with 3-decimal rounding, **100% of positions** had at least one differing rounded
  logit. The largest difference was 0.84 and the top token flipped in 0.24% of positions. Rounding does
  not make a prefill encoder compatible with a step decoder, so both sides must run the identical
  computation.

Overhead that hurts *ratio*: each 2 KB block pays a 9-byte header, a raw 4-byte first token and
range-coder word padding. It also starts with zero context (about 425 tokens per block).

---

## Phase 0: Harness and baseline ✅ (2026-12-25, see `bench/BASELINE.md`)
- [x] venvs: `.venv` (transformers 5.x, new work) and `.venv-v1` (transformers 4.57, faithful v1),
      pinned in `bench/requirements*.txt`.
- [x] `bench/run.py` → `bench/results/results.jsonl`; `bench/report.py` renders the tables.
- [x] `bench/gpu.py` idle-GPU guard, used by every GPU entry point.
- [x] Corpora (`bench/fetch_corpora.py`): news_2025, arXiv Dec-2026 abstracts (1.38 MB; all from
      2026-12-01, so a single-day slice), enwik8 and enwik8_1M.
- [ ] Canterbury: the server returned 503 all day, so retry. This also blocks reproducing alice29
      (paper: 0.39 BPC).
- [x] Baselines: zstd-19, xz-9e, brotli-11.
- [ ] ts_zip / cmix / nncp reference numbers, from their published results or by running them.
- [x] `tests/test_roundtrip.py`: CPU codecs pass. hybrid-v1 **fails** the UTF-8 boundary case.
- [x] Profile (`bench/profile_v1.py`).
- [x] Reproduce: news_2025 matches exactly (0.7457 BPC, 1,356 B).
- [ ] Optional: a larger or more varied unseen set (multi-day arXiv, recent news, code, logs).

### v1 bugs found (fix in v2 and do not carry over)
- `tokenizer.decode` with `clean_up_tokenization_spaces=True` is lossy: about 1–3% of blocks fail to
  round-trip on arXiv and enwik8 text.
- A UTF-8 character split at a 2048-byte boundary is corrupted (`errors="replace"`).
- v2 must also verify each segment at encode time (`decode(encode(x)) == x`) and fall back if it fails.
- The paper's zstd-19 number (3.10x on news) does not reproduce; we measure 2.42x.

## Phase 1: Free wins (same model, same format semantics)
- [ ] Tokenize the **whole file once**, then segment by tokens (fixes the UTF-8 split, removes the
      first-token overhead per block). The Scout still routes by byte range.
- [ ] Use one fixed-size StaticCache, allocated once and reused (no recompiles).
- [ ] Build the CDF **on the GPU**: quantized logits → softmax → integer frequencies (16-bit, min freq 1)
      → cumsum. Encoding needs only `(start, freq)` for the true token, 8 bytes per token instead of 1 MB.
      Decoding does a GPU `searchsorted` on the coder's target value.
- [ ] Replace per-token `constriction.Categorical` with a simple range/rANS coder (numba or a small Rust
      or C extension) that consumes `(start, freq)` pairs.
- [ ] Container v2: magic, version, model id and revision, codec parameters, varint headers.

## Phase 2: Parallelism (the big multiplier)
- [ ] **Lockstep batched codec.** Split the token stream into B independent segments and run all B
      segments one step at a time, with a batched KV cache. Use the **same code path for encode and
      decode**, so the probabilities match by construction on the same hardware and software (no
      reliance on rounding).
- [ ] Optional fast encode via prefill (one forward pass per segment). This *only* works if decode
      reproduces prefill logits exactly, which it does not by default. Treat it as research (see
      Determinism below).
- [ ] Use both GPUs: shard segments across devices.
- [ ] Sweep segment length (256/512/1024/2048/4096) against BPC and throughput. Longer segments give
      better BPC; shorter ones give more parallelism, which matters most for small files.
- [ ] Context grafting: the paper primes segment i+1 with the tail of segment i. **On decode that tail is
      only known after segment i finishes**, so it forces serial or wavefront decoding. Decide whether to
      drop it, pipeline it, or store the graft tokens explicitly.

## Phase 3: Smaller model
- [ ] Candidates, sweeping BPC on unseen text against tokens/s at batch B:
      - Llama-3.2-1B / 3B: same tokenizer as the paper, the cleanest ablation.
      - Qwen2.5/Qwen3 0.5B–1.7B.
      - SmolLM2 135M/360M/1.7B (49k vocab: cheaper LM head, but fewer bytes per token).
      - Gemma-3 270M/1B.
      - Base checkpoints vs instruct (base models usually compress better).
- [ ] Note that bytes per token matters: throughput in MB/s = tokens/s × bytes/token.
- [ ] For tiny models the LM head (vocab × d) dominates the cost. Consider vocab-pruned heads.
- [ ] Weight quantization (int8/fp8 on Ada) for speed. This must stay deterministic in lockstep mode.
- [ ] Optional: a short domain fine-tune of a small model (news/logs) to recover BPC.

## Phase 4: Determinism and portability (research, decide scope)
- [ ] Characterize mismatches: how often do prefill and step logits, or GPU A and GPU B, produce
      *different* rounded values at 3/2/1 decimals?
- [ ] Options: (a) a same-stack guarantee only, recorded in the header; (b) integer or fixed-point
      inference (int8 weights, integer accumulation) for true cross-hardware determinism; (c) encoder-side
      verification by re-running decode on the target stack; (d) coarser logit grids plus a measured
      error rate.
- [ ] Per-segment CRC so a determinism failure is detected and localized, not silent garbage.

## Phase 5: Productize
- [ ] Clean up the CLI (`llm-zip`) and fix the README (it references nonexistent scripts and contains a
      placeholder citation).
- [ ] Streaming I/O and bytes-in/bytes-out (the API is currently str-only).
- [ ] Implement the Scout's lower threshold (τ_min), and stop sending non-UTF-8 data through `str`.
- [ ] Paper follow-up: a Pareto plot of BPC vs MB/s across models, segment lengths and batch sizes.

---

## Decisions (2026-12-25)
1. **Same machine only** for now: encode and decode on the same GPU and software stack. Cross-hardware
   portability (Phase 4) is deferred.
2. **Hardware:** the 2x RTX 6000 Ada, **only when idle**. `bench/gpu.py` enforces this. Never touch a
   GPU that has other processes on it.
3. **Optimize both** compress and decompress speed.
4. **Any model** is fair game.
5. **Follow-up paper** only if the result is substantially better than v1.
