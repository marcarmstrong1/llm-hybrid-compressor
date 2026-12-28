# tasks.md: Hybrid-LLM v2 ("make it usable")

> **Status (2026-12-28): closed with v0.4.1.** Decision: no follow-up paper or technical report. A
> related-work check found bit-exact integer LLM inference already covered (BitExact LLM, SamePath,
> DetLLM, all late 2026) and portable LLM compressors already existing (Taco, TurboNacrith). The
> head-to-head (`bench/portable_h2h`) shows hzip as the densest portable compressor, while Taco is
> about 4x faster to decompress. The README and the paper are the record. Open items below are kept as
> ideas, not plans; the README's "Project status and known gaps" lists the main ones.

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
- [x] ts_zip / cmix / nncp reference numbers (ts_zip measured here; cmix/nncp as published, see `bench/SOTA.md`).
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

## Phase 1+2: v2 codec, lockstep batching ✅ first version (2026-12-25, `llm_compressor/v2/`)
Merged because the forward pass dominates, so the Phase 1 items only pay off once batching exists.
- [x] Tokenize each routed run once and segment by tokens. Each segment starts from BOS (or EOS for
      models without BOS), so there is no raw first token.
- [x] Scout block edges snap to UTF-8 character starts (fixes the v1 split bug). Adjacent same-route
      blocks are merged into runs.
- [x] Tokenizer round-trip check per run (`clean_up_tokenization_spaces=False`), falling back to zstd
      if it fails. A CRC32 per LLM run catches a decoder diverging.
- [x] **Lockstep batched codec** (`engine.py`): B segments per wave, the same forward computation for
      encode and decode, padding lanes fed `start_id`. Bit-exact across processes on the same machine
      (verified).
- [x] Integer CDF on the GPU (`rans.logits_to_cdf`, total 2^28, min freq 1).
- [x] **Interleaved rANS** (`rans.py`): one word stream per wave. Decoding runs entirely on the GPU,
      with no host sync per step.
- [x] Container v2 (`container.py`): magic + version, model registry code, fingerprint (model, revision,
      dtype, prec, mode family), batch, seg_len, runs, waves.
- [x] Fixed StaticCache, allocated up front and reset per wave.
- [x] `mode="graph"`: the full step captured as one CUDA graph. 1.4x faster than eager on 1B, with
      **byte-identical** archives. `inductor` (torch.compile) is slower and produces different bytes.
- [x] Results, batch 64, Llama-3.1-8B-Instruct, eager: news 0.775 BPC (v1: 0.746) at 2.1 KB/s
      (about 10x v1). arXiv full: 0.834 BPC at 5.1 KB/s. enwik8_1M: 0.663 BPC at 5.5 KB/s.
- [x] **Model sweep** (`bench/sweep_models.sh`, graph mode, B=64, all round-trip OK). BPC / KB/s:

      | model                | news   | arXiv full | enwik8_1M | KB/s (arXiv) | VRAM |
      |----------------------|--------|------------|-----------|--------------|------|
      | Llama-3.2-1B-Inst    | 0.900  | 1.009      | 0.872     | 21           | 7 GB |
      | Llama-3.2-1B-Inst B=256 | 0.901 | 1.030    | 0.908     | 50           | 12 GB|
      | Qwen3-0.6B           | 1.085  | 1.076      | 1.011     | 9.7          | 15 GB|
      | Qwen3-1.7B           | 1.028  | 1.012      | 0.946     | 8.6          | 17 GB|
      | Llama-3.2-3B-Inst    | 0.854  | 0.937      | 0.776     | 7.8          | 20 GB|
      | Qwen3-4B-Base        | 0.823  | 0.811      | 0.722     | 5.9          | 26 GB|
      | **Llama-3.1-8B (base)** | **0.744** | **0.800** | **0.613** | 5.2      | 31 GB|
      | Llama-3.1-8B-Instruct| 0.775  | 0.834      | 0.663     | 5.2          | 31 GB|

      Findings: base beats instruct by 4–8% (8B base on news, 0.744, already beats the paper's 0.746).
      Qwen3 is slow for its size: the 152k vocab makes the (B, V+1) int64 CDF big (15 GB VRAM on 0.6B),
      which the fused kernel addresses. Larger B on 1B costs about 2% BPC (shorter segments) for 2.4x speed.
- [x] **Attention-length bucketing** (`attn_bucket=128`, `BucketedStaticLayer`): attention reads only
      the first ceil(t/128)·128 cache slots; one CUDA graph per bucket, sharing a memory pool. Changes
      shapes, so it has its own fingerprint family.
- [x] **Fused Triton lookup** (`fused.py`, `cdf="triton"`): softmax → scale → floor → remainder →
      target lookup / slot search in one kernel, with no (B, V+1) table. Encode and decode call the same
      compiled kernel. Every step checks total == 2^prec. FMA contraction is pinned off
      (`enable_fp_fusion=False`, since Triton 3.10 changes the default), and the Triton version is in
      the fingerprint. Tests: `tests/test_fused.py`; the GPU round-trips run all three engine variants.
- [x] Results, graph + triton + bucket128 (`--tag opt-v2`), all round-trip OK, BPC unchanged:
      - 1B, 200 KB arXiv, B=64: 38 → 46 KB/s compress, 49 KB/s decompress.
      - 1B, full arXiv, B=256: 50 → **81 KB/s** compress, **86 KB/s** decompress (about 485x v1 compress at 167 B/s, 350x v1 decompress at 245 B/s; the cost is BPC: 1.03 vs 0.80 for 8B base on the same file).
      - 8B base, B=64: arXiv 5.2 → 6.8 KB/s at 0.800 BPC; enwik8_1M 5.7 → 7.4 KB/s at 0.613 BPC.
        Still bound by weight reads at B=64.
      - Cross-process check is byte-exact; decoding with a different variant is refused (fingerprint).
- [ ] Record the engine variant (mode family, cdf, attn_bucket) in the header so the decoder can
      configure itself, rather than having to be told and then checking the fingerprint.
- [ ] Re-run Qwen3 with `cdf=triton` (it should gain the most).
- [ ] 8B: larger batch (B=128 at max_seg_len 1024 fits about 16 GB of KV) to amortize weight reads.
- [ ] The fingerprint omits torch/transformers/CUDA versions. Same-machine scope tolerates that, but
      record them (or a hash of them) so an upgrade gives a clear error rather than a CRC failure.
- [ ] Larger batches for small models (attention and CDF grow with B; the weight reads don't).
- [ ] Encode-side work outside the GPU: `rans.encode` runs on the CPU per wave, which is fine now. Move
      it to the GPU or overlap it if it starts to show up.
- [ ] Small files: auto seg_len gives 256-token segments on a 14.5 KB file, which costs BPC (0.775 vs
      0.746). Sweep `max/min seg_len` against throughput. Consider graft-free overlap ideas.
- [ ] rANS flush is 8 bytes per segment (about 5% on a 14.5 KB file). Try a 32-bit-state final flush.
- [ ] Second GPU: shard waves across devices (GPU 1 has been busy all day).

## Phase 3: Smaller model (started 2026-12-25)
- [x] Downloaded base checkpoints: Llama-3.2-1B/3B, SmolLM2 135M/360M/1.7B, Qwen2.5-0.5B/1.5B,
      Qwen3-0.6B/1.7B-Base, Gemma-3 270M/1B-pt (registry codes 17–27).
- [x] **Bug found and fixed: graph mode was wrong for sliding-window models (Gemma-3).**
      `StaticSlidingWindowLayer` keeps its position in a Python int, which the CUDA graph froze at
      capture. Archives still round-tripped (both sides replay the same graph) but scored 2.3 BPC instead
      of 1.25, and graph shared eager's fingerprint, so they would have failed to decode in eager mode.
      Fix: sliding layers are swapped to plain `StaticLayer` (exact while seg_len <= window) in every
      mode, and seg_len is capped at the window. New test `test_graph_matches_eager` (eager and graph
      archives must be byte-identical; `V2_EQUIV_MODELS` selects the models).
- [x] **Sweep** (`bench/sweep_phase3.sh`, tag `sweep-p3`; table: `python bench/pareto.py`). Graph +
      triton + bucket128, all round-trip OK (SmolLM2-1.7B at B=128 OOMs: no GQA). Pareto frontier on
      full arXiv (BPC / min(compress, decompress) KB/s):

      | model            | B   | news  | arXiv | enwik8_1M | KB/s | VRAM  |
      |------------------|-----|-------|-------|-----------|------|-------|
      | Qwen2.5-0.5B     | 256 | 0.943 | 0.994 | 0.935     | 139  | 4 GB  |
      | Llama-3.2-1B     | 256 | 0.819 | 0.930 | 0.808     | 81   | 11 GB |
      | Llama-3.2-1B     | 64  | 0.819 | 0.912 | 0.774     | 29   | 6 GB  |
      | Qwen2.5-1.5B     | 128 | 0.841 | 0.882 | 0.769     | 28   | 10 GB |
      | Qwen3-1.7B-Base  | 64  | 0.870 | 0.859 | 0.781     | 13   | 17 GB |
      | Llama-3.1-8B (seg≤1024) | 128 | 0.745 | 0.824 | 0.641 | 12 | 31 GB |
      | Qwen3-4B-Base    | 64  | 0.823 | 0.811 | 0.722     | 8.4  | 26 GB |

      Findings:
      - **Base vs instruct, Llama-3.2-1B:** 0.930 vs 1.030 on arXiv (−10%) and 0.819 vs 0.900 on news,
        at the same speed. Always prefer base checkpoints.
      - **KV-cache size, not parameter count, sets the speed.** Qwen2.5-0.5B (2 KV heads) runs 3.6x
        faster than Qwen3-0.6B-Base (8 KV heads × 128 dims, 33 GB VRAM at B=256) at similar BPC.
      - Gemma-3 is capped at seg 512 (its sliding window), which hurts it on long files (arXiv 1.16 for
        270M), though it is strong on news (0.82 for 1B).
      - 8B at B=128 with seg≤1024: 1.8x faster than B=64 (12 vs 6.8 KB/s), at +3% BPC from the shorter
        segments.
      - Bigger B means shorter segments on a fixed file, so BPC rises (1B: 0.912 → 0.930). Large inputs
        can have both.
- [x] Large input, enwik8 first 10 MB (`--tag large-p3`), seg 2048, all round-trip OK:
      - Qwen2.5-0.5B, B=1024: 0.919 BPC at 81 / 84 KB/s, *slower* than B=256 (139 KB/s on arXiv).
        At this size the step is compute-bound (attention ∝ B·L, vocabulary kernel ∝ B·V), so B≈256 is
        the sweet spot.
      - Llama-3.2-1B, B=512: **0.772 BPC** at 45 / 46 KB/s.
      - CPU: zstd-19 2.236, xz-9e 2.176, brotli-11 2.164 BPC, so hybrid-v2 is 2.8x smaller than brotli-11.
- [ ] Next speed levers, now that the step is compute-bound at large B: profile the B=256 step (CDF
      kernel ∝ V vs attention vs GEMMs); vocab-pruned LM head; fp8 weights/KV (Ada supports fp8).
- [ ] KV-light architectures are the lever: try fp8 KV cache, or pick models with few KV heads.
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

## Phase 4: Determinism and integrity, same-machine scope ✅ (2026-12-25)
Scope follows the 2026-12-25 decision (same-machine first). Cross-hardware determinism is deferred
(see the bottom of this section).
- [x] **Free integrity check:** a correct rANS decode ends every lane in the initial state RANS_L with
      the word stream consumed exactly (`TorchDecoder.finish`). A divergence raises `IntegrityError`
      naming the wave, run, byte offset and token range, at zero archive bytes. The per-run CRC32
      stays as a second line.
- [x] **Container v3** (v2 is still read): stack hash (crc of torch/CUDA/cuDNN/transformers/triton
      versions, GPU name and compute capability), mode family, cdf, attn_bucket and a flags byte (about
      +8 bytes). A stack mismatch raises `StackMismatchError` with this machine's stack;
      `allow_stack_mismatch=True` tries anyway, and divergence is still detected.
- [x] **Self-configuring decode:** `llm_compressor.v2.codec.decompress(blob)` builds the codec from the
      header (graph mode for the eager family) and caches it.
- [x] **`verify=True`** (`--verify`): every wave is decoded at encode time; runs that do not reproduce
      go to zstd. It costs 2x compress time (1B B=256 arXiv: 83 → 42 KB/s) and the same archive size.
- [x] **Pinned numerics:** `pinned_numerics()` pins the kernel-selecting globals (matmul
      bf16/fp16 reduced-precision reduction, TF32, the SDPA backend enables, deterministic-algorithms
      mode) to PyTorch defaults during each wave, then restores them. Found by the study below:
      a host app setting `allow_bf16_reduced_precision_reduction=False` changed the archive.
- [x] **Determinism study** (`bench/determinism.py`, `bench/results/determinism_*.json`), on
      Llama-3.2-1B B=64 and Qwen2.5-0.5B B=256, fast config, 200 KB arXiv. Byte-identical archives
      under: same-process repeat, fragmented allocator (~15 GB live junk), concurrent GEMM load on the
      same GPU (compress and decode), the host flipping bf16 reduction / TF32 / flash SDPA /
      deterministic algorithms, and a fresh process.
- [x] Tests: `tests/test_integrity.py` (self-describing header, corrupted payload, simulated logit
      divergence detected and localized by the end state, stack mismatch refused then allowed, verify
      fallback, verify produces identical bytes).
- [x] GPU 0 vs GPU 1 (same model of card): the 100 MB enwik8 archive made on GPU 0 decodes byte-exactly
      on GPU 1 (2026-12-25).
- [ ] Deferred (cross-hardware): (b) integer or fixed-point inference; (c) re-decode on the target
      stack before deleting the original (`verify=True` covers the same-stack case); (d) coarse
      logit grids with a measured error rate. Characterize prefill-vs-step and GPU-A-vs-B mismatch
      rates first if this is picked up.

## Phase 5: Productize (2026-12-25)
- [x] **`hzip` package** (`hzip/`): API `hzip.compress(data, preset=...)` / `hzip.decompress(blob)` /
      `compress_file` / `compress_stream`; presets `fast` (Qwen2.5-0.5B), `balanced` (Llama-3.2-1B,
      default), `max` (Llama-3.1-8B). One model resident, cached by decode-relevant settings.
- [x] **CLI** `hzip compress|decompress|info|bench|presets`: stdin/stdout via `-`, refuses to overwrite
      without `-f`, deletes partial output on any error, `--verify`, `--allow-stack-mismatch`,
      `info --check-stack`. Exit codes: 1 error, 2 no idle GPU.
- [x] **Streaming `.hz` format** (`hzip/stream.py`): independent frames (default 16 MB, cut at a newline
      or UTF-8 boundary), end record with total length + CRC32 (this also covers RAW/zstd runs, which
      have no per-run CRC). Memory is bounded by the frame size.
- [x] Idle-GPU guard moved to `hzip/gpu.py` (raises `NoIdleGPU`; `bench/gpu.py` is a shim). Opt-out
      `HZIP_IGNORE_GPU_GUARD=1` for dedicated machines, never used here.
- [x] Packaging: `pyproject.toml` (replaces setup.py), console scripts `hzip` and `llm-zip`. The v1
      imports in `llm_compressor/__init__.py` are now lazy, so v2 does not need constriction.
- [x] Tests: `tests/test_hzip.py` (framing on CPU; API, multi-frame, CLI end-to-end including corruption
      and stdin/stdout on GPU).
- [x] README rewritten for v2 (the v1 section is kept for reproducing the paper).
- [x] **Speed profile** (`bench/profile_v2.py`, B=256): the GPU step loop is 92–96% of compress time
      (tokenize 3.5–6.6%, CPU rANS 0.1%), so CPU/GPU overlap is not worth it. Per-step kernels
      (Llama-3.2-1B / Qwen2.5-0.5B): GEMM 46% / 46% (the LM head alone is about 15%), attention 35% / 20%
      (cutlass mem-efficient FMHA; transformers already packs GQA for q_len 1), norm/rope/elementwise
      12% / 21%, lookup kernel 3.5% / 6%.
- [x] Evaluated and **not done**:
      - Vocab-pruned head: the lookup kernel is ≤6%, and pruning needs an escape code to stay lossless.
      - fp8 (`torch._scaled_mm`, Ada): tensor-wise fp8 GEMM is 1.7x faster than bf16 at M=256, but
        rowwise scaling is 2.6x *slower* on sm89, and unfused per-tensor activation quantization eats
        most of the gain except on the LM head. Worth about 20–30% end to end only with a fused
        activation-quant Triton kernel, at some BPC cost.
- [ ] Next speed work (kernel projects): flash-decoding (split-K) attention kernel (measured 2x above the
      KV-bandwidth bound, so about 15% possible); fused fp8 linear layers; multi-GPU wave sharding
      (needs both GPUs idle to test).

## Phase 6: Paper follow-up (SOTA check done 2026-12-25, see `bench/SOTA.md`)
- [x] Literature check (ts_zip, Nov 2026 Invocation Bottleneck, Oct 2026 High-Throughput, Nacrith,
      Llamazip, FineZip).
- [x] ts_zip measured head to head (`TsZip` adapter in `bench/adapters.py`; needs TSZIP_DIR and
      TSZIP_LIB). It is faster (4–8.5x) but less dense, and **not reproducible on full enwik8 here**
      (1 of 6 decodes correct).
- [x] hzip `fast` on full enwik8: 0.902 BPC (ts_zip 1.106, Nacrith 0.939) at 95 KB/s; round trip
      OK across processes and the archive is reproducible.
- [x] Second GPU (GPU 1, idle 2026-12-25): ts_zip also non-reproducible there (2 of 9 decodes correct
      overall); hzip's GPU-0 enwik8 archive decodes correctly on GPU 1.
- [ ] ts_zip on a different machine or driver.
- [x] Nov 2026 paper's code (Yan et al.) rerun on arXiv / enwik8_1M / enwik8_10M (2026-12-26, table in
      `bench/SOTA.md`). hzip is denser on 2 of 3 files and 2–3.6x faster to decode. Yan is 1% denser
      on 10 MB with `--kv_sink 4` (sliding window).
- [x] `past_key_values` → `cache` (2026-12-26): the engine picks the keyword from the model's forward
      signature. Archives are byte-identical before and after (fast and balanced, news); 141 GPU tests pass.
- [ ] **Scout upper threshold** (paper's τ_max = 3.0 → zstd-19) costs 8% on enwik8_1M (0.935 → 0.862) and
      3% on 10 MB, with no change on arXiv. Before changing the default, check repetitive inputs (logs, CSV,
      code), and consider a cost-based rule (LLM estimate vs zstd size) instead of a fixed ratio.
- [ ] Sliding-window context (with attention sinks) instead of hard segment restarts: Yan gets 0.881 vs
      our 0.892 on enwik8_10M this way.
- [ ] Large-file throughput: cap the segment length under 16 MB frames.

## Phase 7: Portable archives (design: `docs/PORTABILITY.md`)
- [x] Fake-quant probe: W8A8 + int8 LM head + int8 Q/K/V + 2^-16 softmax grid costs +0.6% BPC
      (Llama-3.2-1B) and +2.1% (Qwen2.5-0.5B) on unseen arXiv (`bench/w8a8_probe.py`,
      `bench/int_attn_probe.py`).
- [x] Width sweep (`bench/int_width_probe.py`): W8 A12–16 QKV12–16 = +0.1%; W16A16 = bf16 exactly (both
      models). Decision: the portable mode must keep bf16 BPC and run on CPU and any GPU. 16-bit uses int8
      limb GEMMs (exact).
- [x] Integer reference model `llm_compressor/portable/` (spec hzint-0, Llama and Qwen2): exact bf16 → int
      conversion from bits, all-integer forward. Real BPC equals bf16 (Llama-1B 0.9120 / 0.9120, Qwen-0.5B
      0.9687 / 0.9686; W8 +0.1%). GPU vs CPU tables bit-identical (`bench/portable_bpb.py --xcheck`).
- [ ] Llama-3.1-8B (head_dim 128, d 4096: recheck the RMSNorm and accumulation bounds) and more corpora.
- [x] Spec fingerprint: model id + Hub revision + spec/wbits + `intops.spec_hash()` + RoPE table hash + prec
      (`IntLockstep.spec_string`), recorded in the v4 header.
- [x] Spec hzint-1: K/V cache 16-bit with per-(token, kv-head) power-of-two shifts, attention weights Q.15
      (Llama-1B 0.9119, Qwen-0.5B 0.9686: still bf16 parity).
- [x] `llm_compressor/portable/engine.py` `IntLockstep`: lockstep KV-cache step with the LockstepLM wave API.
      Its step equals the full-sequence reference, and a GPU-encoded wave decodes on the CPU (tests).
- [x] Triton integer decode-attention kernel (`kernels.attn_decode`), bit-exact vs `attend`; CUDA-graph step.
      Llama-1B B=256: 2260 tok/s at t=8, 1518 at t=1016 (from 1042 / 287 before; bf16 engine ~40K).
- [x] Fused kernels wired (CUDA, check off): `limb_linear` (activation quant + int8 tensor-core limb GEMM
      with requantization epilogue) and `freqs_cdf` (remainder to the first max *e*, as in `IntLM.freqs`).
      Bit-exact vs the reference (tests in `tests/test_intops.py`); graph engine still equals the CPU.
      Llama-1B B=256: 7398 / 4003 / 2781 tok/s at t = 8 / 512 / 1016 (35 / 64 / 92 ms per step).
- [x] Tensor-core decode attention (`kernels._attn_decode_tc_kernel`, default; the CUDA-core kernel stays
      as `impl="simt"`): Q.K and P.V on int8 limbs, p shifted by 2^14 with a ones row for the correction.
      Same bits as `attend`; 0.93 ms per layer at L=1016 vs 3.86. Spec limit KV_SHIFT_MAX = 15 (|K/V| <=
      1024) is flagged on every device and raises `KVRangeError` at the end of the wave.
      Llama-1B B=256: 7377 / 6166 / 5350 tok/s at t = 8 / 512 / 1016 (35 / 42 / 48 ms per step).
- [x] Fused decode layer (`IntLM.layer_fused`, CUDA, check off): merged q/k/v and gate/up GEMMs (parts are
      views), `rmsnorm`, `rope_quant_cache` (RoPE + q/k/v quant + cache write + range flag), `silu_mul`,
      residual in the GEMM epilogue. Each kernel bit-exact vs its reference (tests); fused graph engine ==
      reference path for 4 x 200 news steps on Qwen2.5-0.5B and Llama-3.2-1B.
      B=256, tok/s at t = 8 / 512 / 1016: Llama-1B 21196 / 12057 / 9794; Qwen-0.5B 34011 / 23958 / 19010.
      Llama-1B step GPU time 11 ms: GEMMs 7.0, freqs_cdf 1.6, attention 1.1, the rest 1.1.
- [x] GEMM tile tuning (`kernels._gemm_cfg`, sweep of BM/BN/BK/warps/stages at M = 256; every config gives
      the same integers): 8-15% per GEMM, LM head 2.40 -> 2.10 ms. Engine, clean A/B on an idle GPU:
      Llama-1B 20.0K / 12.1K / 9.75K -> 21.0K / 13.1K / 10.3K tok/s at t = 8 / 512 / 1016; Qwen-0.5B
      unchanged (±1%). The LM head is still ~4x its weight-read bound: split-K or a vocab-pruned head next.
- [ ] Faster freqs_cdf (1.6 ms of the 11 ms Llama-1B step).
- [x] **Context carry across segments** (measured 2026-12-27, bf16 Llama-3.2-1B, 2048-token segments,
      code length of segment k with the last C tokens of segment k-1 as uncoded context;
      scratch `carry_probe.py`):

      | C | enwik8 1 MB | arXiv Dec-2026 (1 MB) |
      |---:|---:|---:|
      | 0 (today) | 0.6953 | 0.9038 |
      | 128 | -2.6% | -1.6% |
      | 512 | -3.7% | -2.1% |
      | 1024 | -4.4% | -2.3% |

      Much more than the ~1% guessed earlier. The catch: the decoder only knows segment k-1 once it has
      decoded it, so carry works across *waves*, not within one. Needs a stream-major layout (lane j
      codes consecutive segments over successive waves) and an uncoded prefill of C tokens per segment
      (both sides run the same prefill, so lockstep holds). Files that fit one wave (about B x seg_len
      tokens, ~2 MB at B=256) get nothing unless they are split into more, shorter waves, which costs
      speed. Format change (container version or flag + carry length).
      **Built 2026-12-27 (portable only, opt-in `carry=C`): container v5** = v4 + a `carry` varint;
      stream-major waves (`container.segment_waves`), C uncoded prefix steps per lane from wave 1 on
      (`IntLockstep.encode_wave/decode_wave(prefix=)`); carry 0 still writes v4. Tests: carry round trips
      (all CASES), v5 header, layout helpers, GPU encode -> CPU decode. Real codec, portable Llama-1B,
      enwik8_10M, one idle RTX 6000 Ada (all round trips ok):

      | max_seg_len | carry | seg_len | waves | bits/byte | compress KB/s |
      |---:|---:|---:|---:|---:|---:|
      | 2048 | 0 (today) | 2048 | 5 | 0.7722 | 29.8 |
      | 2048 | 128 | 1920 | 6 | 0.7592 (-1.7%) | 25.3 (-15%) |
      | 2048 | 512 | 1536 | 7 | 0.7599 (-1.6%) | 22.0 (-26%) |
      | 2560 | 0 | 2560 | 5 | 0.7642 (-1.0%) | 22.4 (-25%) |
      | 2560 | 128 | 2432 | 5 | 0.7547 (-2.3%) | 22.4 (-25%) |
      | 2560 | 512 | 2048 | 5 | 0.7557 (-2.1%) | 23.2 (-22%) |

      Gains are below the probe because wave 0 has no carry and the carry eats segment length. Best
      trade: carry 128 at the normal cap. The prefix costs C sequential steps per wave; a batched
      prefill would cut most of that cost.
- [x] Portable peak memory: ~27 GB for Llama-1B at B=256, seg 2048 (`balanced` ~12 GB). Measured at load:
      weights kept as **int64** next to their int8 limbs (~10 GB) and the embedding as int64 (2.1 GB);
      K/V cache int16 is 8.6 GB (spec). Done (2026-12-27, CPU-verified, GPU measurement pending):
      `IntWeight` stores int16/int8 only and on CUDA drops even that once the limbs exist (they are an
      exact copy; `w` rebuilds); q/k/v and gate/up are row views of the merged weight
      (`IntWeight.view`); the embedding is int32 when it fits. Fixtures still decode and re-encode
      byte-identical on the CPU. **Measured (GPU): model 12.0 -> 3.5 GB after load; portable end to
      end on arXiv peak 27.2 -> 16.2 GB, same archive size (160,821 bytes).** What is left is the K/V
      cache (int16 + int8 shifts, 17 GB at B=256 and seg 2048; less at the auto seg length): it is the
      spec, so a smaller batch or segment is the only lever there. Portable GPU suites (with carry and level 1): 71 passed.
- [x] Portable end to end (hzip, one RTX 6000 Ada, before GEMM tuning): arXiv Dec-2026 0.930 bits/byte
      (= balanced), 52 / 51 KB/s compress / decompress; news_2025 0.829. CPU lanes trimmed to the real
      segments (bit-identical; 300-byte CPU compress 284 s -> 1.5 s).
- [x] Codec: `HybridV2(portable=True)` writes container v4; a `KVRangeError` wave sends its runs to zstd.
      hzip preset `portable` (Llama-3.2-1B, B=256); with no idle GPU a portable codec runs on the CPU.
      Tests: `tests/test_portable_codec.py` (CPU round trips incl. empty/1-byte/unicode/binary/mixed,
      v4 header, fingerprint refusal, KV fallback, hzip dispatch; RUN_GPU=1 adds GPU encode -> CPU decode).
- [x] Fused kernels gated on compute capability 8.0+ (`model.kernels_supported`); older GPUs use the
      torch integer path (no graph).
- [x] **First cross-machine validation (2026-12-26): Colab A100-SXM4-40GB (sm80, fused kernels on), torch
      2.14.1+cu130, Triton 3.8.0, Python 3.13: ALL BIT-EXACT.** The 3 fixtures decode on the A100 and on
      Colab's CPU, and re-encode to identical bytes on both. Log: `bench/portability/colab_a100_2026-12-26.json`.
- [x] **Colab Tesla T4 (sm75, fused kernels off: torch integer path on a GPU), same software: ALL BIT-EXACT.**
      Log: `bench/portability/colab_t4_2026-12-26.json`.
- [x] **Colab NVIDIA L4 (sm89, fused kernels on), same software: ALL BIT-EXACT.**
      Log: `bench/portability/colab_l4_2026-12-26.json`.
- [x] Kernel level 1 for sm75 (T4), built 2026-12-27, GPU test passed on sm89 (forced level 1): the Triton kernels without
      int8 `tl.dot` (rmsnorm, RoPE + cache write, SiLU, CUDA-core attention `impl="simt"`, freqs_cdf)
      plus torch `_int_mm` limb GEMMs, all in one CUDA graph (`model.kernel_level`, `set_kernel_level`;
      test `test_kernel_level1_graph_engine_matches_reference_and_cpu` forces level 1 on sm80+).
      Why: the torch path issues ~6000 tiny ops per step (CPU profile: 197 ms/step at B=4, only ~25%
      in GEMMs), so on a GPU it is launch-bound. Validate on Colab T4 (notebook now reports kernel_level).
      First T4 run (2026-12-27) failed: Triton 3.8 (Colab's) crashes in `TritonGPUCoalesce` on the
      CUDA-core attention kernel, on every arch (an integer `//`/`%` on a 3-D-reduction layout; Triton 3.9
      is fine, and sm80+ never uses this kernel). Fix: the kernel writes num and den, exact torch floor
      division finishes. Reproduced and checked here with Triton 3.8.0 in a scratch dir: all five level-1
      kernels compile for sm75; attention + level-1 tests pass under 3.8 on sm89 (41).
      **Colab T4 rerun (2026-12-27): kernel_level 1, ALL BIT-EXACT; news_2k GPU decode 169 s -> 26.8 s
      (6.3x; CPU 180 s).** Log: `bench/portability/colab_t4_level1_2026-12-27.json`.
- [ ] CPU speed (not scheduled): B=4 ~200 ms/step, B=32 ~760 ms/step (~42 tok/s), B=128 ~2.8 s/step (~45
      tok/s: throughput plateaus, so batching does not rescue it; freqs 750 ms, _qlinear 820 ms at B=128). At B=32 `freqs` is
      206 ms (~30 int64 passes over B x V) and `_qlinear` 325 ms (fp64 GEMMs read 8 bytes/weight). CPU
      `torch._int_mm` is exact but not faster at small M. A fused CPU freqs/epilogue (C++ or a CPU
      Triton backend; integer ops are exact under any fusion) is the obvious lever.
- [ ] T4 / pre-sm80 GPU path is as slow as the CPU (news_2k decode 169 s vs CPU 175 s). Profile it (fp64
      GEMMs/attention on a GPU with 1/32-rate fp64?); a Triton path without tl.dot int8, or int8 _int_mm
      where the shape allows, would make older GPUs useful.
- [ ] More cross-machine validation with `bench/colab_portable.ipynb` (A100, L4 and T4 are done, above):
      H100 (sm90, wgmma), an Arm CPU, Apple silicon; Llama-1B fixtures (gated model); and the bf16
      negative control (a v3 fixture made on a GPU here, expected to be refused elsewhere).
- [x] GPU tests for the codec change: full suite 201 passed (RUN_GPU=1), portable suites 60 passed.
- [ ] bf16 v3 fingerprint records revision "?" under transformers 5 (`config._commit_hash` is gone);
      use `portable.model.resolve_revision` there too (changes v3 fingerprints: old archives refused).

---

## Release 0.3.0 hardening (2026-12-27)

Asked: is the repo ready to show? Gaps found and fixed:

- [x] **Default preset `portable`** (was `balanced`, whose archives decode only on the same GPU model and
      software versions). Same density as balanced; ~55 KB/s instead of ~85.
- [x] **Container v6** for the bf16 presets: v3 + the readable stack description, so a
      `StackMismatchError` names the versions to install (v3 recorded only a crc32). v3 still read.
- [x] **`ModelAccessError`**: a gated (Llama) or uncached model gives instructions (accept the license,
      `hf auth login`, or `-p portable-fast`) instead of a transformers traceback.
- [x] **Preset `portable-fast`** (Qwen2.5-0.5B integer, no Hub login). Measured, one RTX 6000 Ada: arXiv
      Dec-2026 0.994 bits/byte, 100 / 105 KB/s, 7.0 GB peak; news_2025 0.952.
- [x] CPU CI (`.github/workflows/tests.yml`, two parallel jobs); version 0.3.0; README updated
      (default, presets, install/login, limitations incl. model hosting and the ~40 s load, roadmap).
- [x] **Slow start** fixed (2026-12-27): the derived integer tensors are cached as one safetensors file
      in `~/.cache/hzip` (`model.derived_tensors`), keyed by model, revision, weight bits and a hash of
      the derivation code, with a sha256 checked on every load (a corrupt entry is rebuilt, never used).
      Llama-3.2-1B: 37.3 s -> 1.2 s, tensors identical; 3.3 GB on disk. RoPE rows are cached to 4096
      and sliced (exact). Tests: cache == fresh derivation, a flipped bit is detected and rebuilt.

## Speed round 2 (2026-12-27, one RTX 6000 Ada, Llama-3.2-1B portable, B=256)

- [x] **CDF-free lookup** (`kernels.freqs_lookup`, engine `step_lookup`): the coder reads one (symbol,
      start, freq) per lane, so the 262 MB CDF is no longer written. Block sums + one-block scan, same
      integer frequencies (tests vs the CDF incl. first/last symbol, slot edges, block edges; Triton 3.8
      and 3.9; compiles for sm75). Tail 1.58 -> 0.99 ms. Step: t=8 12.28 -> 11.80 ms, t=1016 24.44 ->
      23.92 ms, t=1900 37.83 -> 37.22 ms (+2-4%).
- [x] **Carry prefix**: a batched prefill is 4x faster on the CPU (3.7 s vs 15.0 s for 64 tokens, B=4)
      but 5.5x slower on the GPU (10.2 s vs 1.8 s for 128 tokens: it runs the unfused integer path), so
      the CPU prefills and GPUs run C captured steps. Same archive bytes either way (test). The prefix
      was never the carry cost: 1.8 s per wave, <3% of compress time. Carry's cost on enwik8_10M (24%)
      is the shorter segments and wave rounding (seg 1920 -> 6 waves instead of 5). carry 128 archive
      byte-identical to before (949,056 bytes).
- [ ] **LM head**: 1.91 ms, ~2.4x its floor (4 int8 GEMMs, ~537 G int8 ops + 262 MB int64 logits);
      tile sweeps found nothing better. Options: fuse the row max into the epilogue (saves one logits read
      in the lookup, ~0.25 ms), int32 logits (needs a range rule in the spec).
- [ ] **Attention dominates at long context**: step 11.8 ms at t=8 vs 37 ms at t=1900. K/V reads are
      ~530 MB per layer per step at t=1016 (int16 K and V, 256 lanes); the exact two-pass softmax reads
      K twice. Storing pass-1 scores instead of re-reading K would cut ~1/6 of that traffic.
- [ ] PyPI release.

## Decisions (2026-12-25)
1. **Same machine only** for now: encode and decode on the same GPU and software stack. Cross-hardware
   portability (Phase 4) is deferred.
2. **Hardware:** the 2x RTX 6000 Ada, **only when idle**. `bench/gpu.py` enforces this. Never touch a
   GPU that has other processes on it.
3. **Optimize both** compress and decompress speed.
4. **Any model** is fair game.
5. **Follow-up paper** only if the result is substantially better than v1.
