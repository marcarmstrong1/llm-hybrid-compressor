# Portable archives: design notes (draft, 2026-12-26)

> **Status (2026-12-26): portable archives work end to end.** `HybridV2(portable=True)` / the hzip
> `portable` preset writes container v4 archives from the all-integer model (spec `hzint-1`, Llama and
> Qwen2 families) at bf16-level BPC. A GPU-made archive decodes on the CPU and the CPU re-encodes the
> same bytes (tests). The fused GPU engine runs at about 21K tok/s (Llama-3.2-1B) and 34K tok/s
> (Qwen2.5-0.5B) at B=256. Validated bit-exact on Colab A100, L4 and T4 and their CPUs (see Cross-machine results).

**Goal:** an `.hz` archive made on one machine decodes on any other supported machine. Today it
decodes only on the same GPU model with the same software stack (`StackMismatchError` otherwise).

## Why archives are tied to the stack today

Decoding has to recompute the encoder's probability tables bit for bit. Floating-point results
depend on the *order* of operations, and that order is chosen by things that differ between machines:

| source | varies with | example |
|---|---|---|
| GEMM algorithm (cuBLAS / cuBLASLt heuristics, split-K, tile shape) | GPU model, CUDA/cuBLAS version, batch shape | the same `x @ W` gives different last bits on Ada vs Hopper |
| Tensor-core MMA internals (accumulation order and width inside one instruction) | GPU architecture | `mma.sync` (sm80/89) vs `wgmma` (sm90) |
| Attention kernel (FMHA variant, split-KV) | GPU, torch version, sequence length | |
| Reductions (RMSNorm mean, softmax max/sum) | kernel launch config, torch version | |
| Transcendentals (`exp`, `rsqrt`, SiLU) | libdevice / `ex2.approx` implementation | |
| Compiler (FMA contraction, fusion) | Triton / nvcc version | why Triton is pinned and in the fingerprint |

Yan et al. (arXiv 2611.05871) make every kernel batch-invariant with a fixed reduction order. That
fixes **shape** dependence on one GPU. Their paper states that losslessness holds only for the same
kernels, GPU architecture and n; cross-GPU decoding is not tested.

## Options

### A. Fixed-order float kernels (Yan-style, extended)

Write every op ourselves in fixed order, in FP32 on CUDA cores (no tensor cores), with correctly
rounded or self-implemented transcendentals and FMA contraction pinned.

- IEEE-754 FP32 add, mul and FMA are exactly specified, so the same op sequence gives the same
  bits on any compliant device.
- Weaknesses:
  - Every elementwise op has to be owned, not just GEMM and attention.
  - Compiler upgrades can still reorder operations.
  - CUDA-core FP32 is about 4x below FP16 tensor-core throughput on Ada, so a large slowdown.
- Portability: same vendor, probably; not CPU without great care.

### B. Integer-only inference (recommended direction)

Weights int8 (per-channel scales), activations int8 (per-token scales), int32 accumulation.
Requantization, RMSNorm, softmax, SiLU and RoPE use fixed-point integer arithmetic (I-BERT /
I-LLM style).

- **Integer addition is associative.** The result is exact whatever the tile shape, split-K,
  reduction tree, tensor-core instruction, compiler or device. GEMMs can then use any fast kernel,
  int8 tensor cores included, and remain portable.
- The archive depends only on the quantized model and our integer op definitions, both of which we
  hash. CUDA, cuBLAS, torch, Triton and GPU model drop out of the stack hash.
- A slow pure-NumPy reference decoder becomes possible: it decodes on a CPU, checks any GPU
  implementation, and makes long-term archival credible.
- Speed: int8 tensor cores on Ada are about 2x FP16, and weights and KV cache are half the bytes. It
  could be *faster* than today's bf16 path, but the nonlinear parts in fixed point need careful
  kernels.
- Precedent: Ballé et al. 2019 (integer networks for image compression); integer-only discrete flows
  (ICML 2022); 2026 LiDAR codec with integer-only bit-exact inference. No LLM text compressor is
  known to do this.

### C. Robust coding over float (rejected)

Quantize probabilities coarsely and hope cross-device error stays below the rounding margin. The
encoder cannot know the decoder's error, and errors compound through 20+ layers. Invariant 2 in
CLAUDE.md already rules this out.

## First measurement: what does integer arithmetic cost in BPC?

Fake-quant probe (float simulation of the integer rounding), 300 KB of unseen arXiv (Dec 2026),
1024-token windows. Quantization is naive symmetric with no calibration and no SmoothQuant.

| model | bf16 | W8 | W8A8 | + int8 LM head | + int8 Q/K/V, P on 2^-16 grid | P 2^-12 | P 2^-8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.2-1B | 0.9120 | 0.9128 | 0.9167 | 0.9169 | **0.9172 (+0.6%)** | 0.9173 | 0.9219 |
| Qwen2.5-0.5B | 0.9687 | 0.9695 | 0.9757 | 0.9779 | **0.9891 (+2.1%)** | 0.9885 | 0.9930 |

- Linear layers in int8 cost about 0.5–0.9% BPC.
- Attention in int8 is free for Llama. For Qwen it costs about 1.1% more, probably from Qwen2's
  K-projection outlier channels. Per-channel K scaling or a K smoothing transform is the usual fix.
- A 12-bit softmax grid is enough.
- Not yet simulated: fixed-point RMSNorm, SiLU, RoPE and exp. Fixed point at 16+ bits should be
  far below int8 noise, but this needs measuring.

Scripts: `bench/w8a8_probe.py`, `bench/int_attn_probe.py` (e.g. `... bench/data/unseen/arxiv_2026_12.txt 300000`).

## Keeping compression the same (decided 2026-12-26)

**Requirement:** the portable mode must match the bf16 BPC. It is a separate mode, the default
stays as it is, and it must decode on CPU and on any GPU.

Integer arithmetic is exact at *any* width, not just 8 bits, so precision is a dial. Width sweep
(`bench/int_width_probe.py`, same 300 KB of arXiv, quantized linears computed in fp32 so wide grids
are not re-rounded to bf16; softmax P on a 2^-16 grid):

| config | Llama-3.2-1B | Qwen2.5-0.5B |
|---|---:|---:|
| bf16 (today) | 0.9120 | 0.9687 |
| W8 A8 QKV8 | 0.9175 (+0.6%) | 0.9884 (+2.0%) |
| W8 A16 QKV8 | 0.9133 | 0.9798 |
| W8 A12 QKV12 | 0.9129 (+0.1%) | 0.9696 (+0.1%) |
| W8 A16 QKV16 | 0.9128 (+0.1%) | 0.9694 (+0.1%) |
| W16 A16 QKV16 | **0.9119 (±0)** | **0.9687 (±0)** |

Findings:
- The 8-bit loss is almost all in the **activations and Q/K/V**, not the weights. 12–16-bit
  activations bring it to +0.1%; 16-bit weights close the last 0.1%.
- No integer GPU hardware does 16-bit products, but limb splitting makes them exact on int8
  tensor cores. A 16-bit activation is `hi·2^8 + lo`, giving two int8 GEMMs (lo as an unsigned
  limb, or signed with an offset), combined in int32/int64 with shifts. Every partial product is
  exact, so the result is too. This is the Ozaki-scheme idea (FP64 emulated on int8 tensor cores),
  used here for exactness rather than FP64.
- Cost: int8 tensor cores run at about 2x FP16 on Ada/Ampere/Hopper.
  - W8A16 = 2 int8 GEMMs, about the same GEMM time as bf16 today, with half the weight bytes.
  - W16A16 = 4 int8 GEMMs, about 2x the GEMM time (GEMM was 46% of the step, so roughly 1.5x the
    step).
- int32 overflow: a 16×8-bit limb product summed over K = 14336 (8B MLP) is at most
  255·127·14336 ≈ 4.6e8 < 2^31, safe per limb. Combine limbs in int64.
- CPU: the same integer GEMMs map to VNNI / AMX-INT8 (x86) and SDOT/I8MM (Arm), and are exact there
  as well. NumPy int64 matmul is the slow, always-correct reference.

Other ways to keep BPC, if a narrower width is wanted later for speed:
1. **Calibration** (SmoothQuant scaling, per-channel K, GPTQ-style weight rounding): usually halves
   the 8-bit loss. Cheap.
2. **A bigger model at the same speed.** int8 halves weight and KV bytes, so a portable Llama-3.2-3B
   could run near the bf16 1B's speed and beat its BPC. Measure.
3. **Quantization-aware fine-tuning** (distill from the bf16 model on generic text, never on test
   corpora). This can recover W8A8 to near bf16, but it means a custom checkpoint to host and version.

**Proposed portable preset:** W8A16 with QKV16 (≈ +0.1%) as the speed point, and W16A16 as the
"identical to bf16" point. Pick after measuring the real kernels.

## Integer reference model (built 2026-12-26)

`llm_compressor/portable/intops.py` holds the exact primitives:
- power-of-two activation quantization;
- int8-limb GEMMs via `torch._int_mm`, and an fp64 GEMM whose integer operands keep it exact;
- integer isqrt, bitlen and division;
- a two-level exp2 table in Q.30, built with mpmath and hashed.

`llm_compressor/portable/model.py` holds `IntLM`. It converts the bf16 checkpoint to integers
**exactly from its bits** (frexp; no float rounding), so any machine derives the identical integer
model from the Hugging Face checkpoint, and there is no converted file to host. Formats:
- residual stream: int64 at 2^-20;
- GEMM inputs: 16-bit with per-token power-of-two shifts;
- weights: 16 or 8 bits per output row;
- K/V: 2^-8 fixed point, 24 bits;
- RoPE: mpmath tables;
- RMSNorm: integer isqrt;
- SiLU and softmax: the exp2 table;
- output: an integer frequency table summing to 2^28.

Measured on 300 KB of unseen arXiv (`bench/portable_bpb.py`, 1024-token windows). Integer = real
code length from the integer frequency tables (prec 28):

| model | bf16 cross-entropy | integer W16 | integer W8 |
|---|---:|---:|---:|
| Llama-3.2-1B | 0.9120 | **0.9120** | 0.9129 |
| Qwen2.5-0.5B | 0.9687 | **0.9686** | 0.9693 |

GPU (int8-limb GEMMs, `--check` asserting every overflow bound) vs CPU (fp64 GEMMs): identical
frequency tables on 512 tokens for both models (`--xcheck 512`). `tests/test_portable.py` checks
valid tables, CPU limb vs fp64, prefix consistency and GPU vs CPU (SmolLM2-135M).

Unoptimized speed: about 800–1100 tok/s in full-sequence mode (no KV cache, no batching, fp64
attention), against about 40K tok/s for the bf16 engine. The engine work is next.

## Cross-machine results

| date | hardware | software | fused kernels | result |
|---|---|---|---|---|
| 2026-12-26 | RTX 6000 Ada (sm89) <-> x86 CPU (this machine) | torch 2.16.0+cu132, Triton 3.9.0, Python 3.12 | yes | bit-exact both ways (tests) |
| 2026-12-26 | Colab A100-SXM4-40GB (sm80) + Colab x86 CPU | torch 2.14.1+cu130, Triton 3.8.0, transformers 5.24.1, Python 3.13 | yes | **all bit-exact**: decode + re-encode of the 3 fixtures |
| 2026-12-26 | Colab NVIDIA L4 (sm89) + Colab x86 CPU | same as the A100 run | yes | **all bit-exact** |
| 2026-12-26 | Colab Tesla T4 (sm75) + Colab x86 CPU | same as the A100 run | no (torch integer path) | **all bit-exact** |
| 2026-12-27 | Colab Tesla T4 (sm75) + Colab x86 CPU | same as the A100 run | kernel level 1 | **all bit-exact**; news_2k GPU decode 26.8 s (was 169 s), CPU 180 s |

The A100 run differs from the machine that made the fixtures in GPU architecture, torch, CUDA, Triton,
transformers and Python, and it still produced identical bytes, which is what the integer design
predicts. The T4 cannot run the fused kernels (sm80+), so it exercised the separate torch integer path
on a GPU, and that matched too. The L4 shares the RTX 6000 Ada's architecture (sm89) but not its
software stack, and also matched. Three GPU architectures, both code paths and two CPUs agree.

On the T4 the GPU path is no faster than the CPU (news_2k: 169 s vs 175 s): without the fused kernels
the torch path is not tuned for GPUs, and the T4's fp64 throughput is low.

## Container v4 (built 2026-12-26)

Header: magic, version 4, model, fingerprint, prec, batch, seg_len, flags; runs and waves as in v3.
No stack hash and no engine fields. The fingerprint is the crc32 of

    model id | Hub revision (snapshot commit) | hzint-1-w16 | intops table hash | RoPE table hash | prec

and a mismatch is refused with both spec strings in the message. The rANS end-state and CRC checks
are unchanged. The spec range limit (K/V shift <= 15) is checked on every device; a wave that exceeds it
raises `KVRangeError` and its runs go to zstd (deterministic, so every encoder makes the same choice).

The fused Triton kernels need compute capability 8.0+ (int8 `tl.dot`); older GPUs (T4) and the CPU run
the torch integer path, which gives the same bits. Fixtures for the cross-machine check:
`bench/make_portable_fixtures.py` -> `bench/fixtures/portable/` (Qwen2.5-0.5B, not gated, B=4; made on
the CPU, since portable archives are the same bytes on every device).

## Kernel levels (2026-12-27)

`model.kernel_level(device)` picks the code path; all three give the same bits.

| level | devices | path |
|---:|---|---|
| 2 | sm80+ (A100, L4, Ada, H100) | all fused Triton kernels, incl. the int8 `tl.dot` limb GEMM and tensor-core attention, one CUDA graph |
| 1 | sm75-79 (T4) | Triton kernels without `tl.dot` (rmsnorm, RoPE + cache write, SiLU, CUDA-core attention, freqs_cdf), torch `_int_mm` limb GEMMs, one CUDA graph |
| 0 | CPU, or no Triton | the torch integer reference |

Level 1 exists because the level-0 path issues ~6000 small ops per step and is launch-bound on a GPU
(T4: 169 s vs 175 s on its CPU). Validated on a Colab T4 (2026-12-27, Triton 3.8): all bit-exact, news_2k GPU decode 169 s -> 26.8 s
(CPU 180 s). Log: `bench/portability/colab_t4_level1_2026-12-27.json`. Triton 3.8 could not compile an
integer division on the CUDA-core attention kernel's reduction layout, so that final division runs in torch.

## Memory (2026-12-27)

`IntWeight` keeps int8/int16 weights only, and on CUDA drops them once the int8 limbs exist (an exact
copy); merged q/k/v and gate/up are row views; the embedding is int32. Llama-3.2-1B: model 12.0 -> 3.5 GB
after load, portable end to end on arXiv peak 27.2 -> 16.2 GB, same archive bytes. The int16 K/V cache
(~17 GB at B=256, seg 2048) is the spec; a smaller batch or segment is the lever there.

## Container v5: context carry (2026-12-27)

v4 plus a `carry` varint C after seg_len (carry 0 writes v4). Segments are laid out stream-major: with
W waves, lane j codes segments j·W .. j·W+W-1, one per wave. From wave 1 on, each lane first runs the last
C tokens of its earlier segments as uncoded context (positions 0..C-1, left-padded with the start token)
and codes its segment at positions C onward. The decoder has decoded those tokens in the previous wave,
so both sides run the same steps. Opt-in (`HybridV2(portable=True, carry=C)`); measured on enwik8_10M,
carry 128 gives -1.7% bits/byte for -15% speed (table in `tasks.md`).

## Validation hardware

Colab is available (user, 2026-12-26). It offers T4 (sm75, Turing: no bf16, has int8 tensor
cores), L4 (sm89, a different Ada die from ours) and A100 (sm80), plus its x86 CPU, all with
different drivers and CUDA versions from this machine. Test matrix: encode here, then decode on each
Colab GPU and on CPU. Also decode Colab-made archives here, and run the bf16 mode as the negative
control (expected: `StackMismatchError`, and with `allow_stack_mismatch` an `IntegrityError`, not
silent corruption).

## Plan

1. ~~**Finish the accuracy study**~~ (done: the real integer model matches bf16; see above).
   - fixed-point RMSNorm, SiLU, RoPE and exp;
   - K smoothing for Qwen;
   - calibrated scales (SmoothQuant-style, with static or per-token activation scales);
   - all presets, including 8B.

   Go/no-go: equal BPC (within 0.2%) for `balanced` at W8A16 or W16A16 (see the section on keeping
   compression the same).
2. ~~**Integer reference model**~~ (done: `llm_compressor/portable/`, torch integer ops on CPU and
   GPU). It is slow but exact, and it is the specification. Define the quantized model format (int8 weights, scales as integer multiplier
   plus shift), with its hash recorded in the header.
3. ~~**GPU integer engine**~~ (done: `portable/engine.py`, `portable/kernels.py`):
   - `torch._int_mm` / int8 tensor cores for GEMMs;
   - Triton kernels for the fixed-point nonlinear ops, written with integer ops only, so compiler
     changes cannot alter results;
   - CUDA graph capture as today.

   Must match the reference exactly on every op.
4. ~~**Container v4**~~ (done, see "Container v4" below): a portable flag. The stack hash is replaced by the integer-spec version and the
   quantized-model hash. The rANS end-state and CRC checks stay.
5. **Cross-device validation:**
   - GPU 0 vs GPU 1;
   - GPU vs CPU reference;
   - different torch/CUDA/Triton versions (separate venvs);
   - ideally a different GPU generation (borrowed or cloud machine).
6. **Paper angle:** the first LLM text compressor with archives that are portable by construction.
   This is substantially beyond the IntelliSys paper, Yan et al. (same-arch only) and ts_zip (2/9
   decodes here).

## Open questions

- Is the fixed-point softmax normalizer (a division) exact enough with integer reciprocal plus
  shift? It must be *deterministic*, not *accurate*; any fixed rule is fine.
- Mixed widths: 16-bit only where it matters (Q/K/V, down_proj input), 8-bit elsewhere.
- Does `torch._int_mm` behave the same across versions? Integer GEMM is exact, so yes as long as
  int32 never overflows: |sum| ≤ 127·127·K, K ≤ 14336 for 8B → 2.3e8 < 2^31. OK.
