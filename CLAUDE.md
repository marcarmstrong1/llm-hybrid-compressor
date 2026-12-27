# CLAUDE.md

## What this is

Reference code for *"Investigating the Fundamental Limit: A Feasibility Study of Hybrid-Neural Archival"*
(Armstrong et al., arXiv:2603.25526, accepted at IntelliSys 2026).

Lossless text compression: an LLM predicts the next token, and a range coder encodes the real token under
that distribution. A zstd "Scout" sends blocks that are not text-like to CPU zstd-19.

Paper results (Llama-3-8B-Instruct, FP16, RTX 3090):
- alice29.txt: 0.39 BPC (20.5x). The model has memorized this text.
- Dec-2025 news, written after the model's training cutoff: 0.75 BPC (10.7x). This is the honest benchmark.
- Speed: about 100 B/s (alice29 took 22.8 min). That is about 2600x slower than zstd, which is the problem
  this work is fixing.

**Current goal:** make it usable. Target at least 100x faster on compress and decompress, with a smaller
model, keeping BPC on *unseen* text close to the paper. See `tasks.md`.

## Layout

- `hzip/`: **the user-facing package**: API (`hzip.compress/decompress`), presets, `.hz` stream
  frames (`stream.py`), CLI (`cli.py`, console script `hzip`) and the idle-GPU guard (`gpu.py`; `bench/gpu.py`
  is a shim). Packaging is `pyproject.toml`. Default preset: `portable` (`portable-fast` = Qwen, no Hub
  login). `ModelAccessError` turns gated/uncached-model failures into instructions. CI: CPU tests in
  `.github/workflows/tests.yml`.
- `llm_compressor/v2/`: **the new codec**. `codec.py` (`HybridV2`, bytes to bytes), `engine.py`
  (`LockstepLM`, the batched lockstep model runner with eager/graph/inductor modes and optional
  `attn_bucket` attention-length bucketing), `fused.py` (Triton logits → rANS lookup kernel,
  `cdf="triton"`), `rans.py` (interleaved rANS and `logits_to_cdf`), `container.py` (format v3/v6, model
  registry, Scout; bf16 archives are written as v6 = v3 + the readable stack description). Decode any archive with `codec.decompress(blob)`, which configures itself from
  the header. Fastest configuration today: `mode="graph", cdf="triton", attn_bucket=128`.
  Use base checkpoints, not instruct (about 10% better BPC). Speed is set by KV-cache size more than by
  parameter count. Current picks: Qwen2.5-0.5B (fastest) and Llama-3.2-1B (balanced), both at B=256;
  Llama-3.1-8B for the best BPC. Pareto table: `python bench/pareto.py`.

- `llm_compressor/portable/`: **portable integer model** (spec `hzint-1`, container v4 via
  `HybridV2(portable=True)` / hzip preset `portable`). `intops.py` holds the exact primitives (int8-limb
  GEMMs via `torch._int_mm`, fp64 GEMMs with integer operands below 2^53, an mpmath exp2 table);
  `model.py` holds `IntLM`, an all-integer Llama/Qwen2 forward whose frequency tables are identical on
  every CPU and GPU; `engine.py` the lockstep `IntLockstep`; `kernels.py` the fused Triton integer
  kernels, each bit-exact against its torch reference. `model.kernel_level`: 2 = all fused kernels
  (sm80+), 1 = Triton without `tl.dot` plus `_int_mm` GEMMs (sm75, T4), 0 = torch reference (CPU).
  Opt-in `carry=C` writes container v5 (stream-major waves, C uncoded context tokens per lane from
  wave 1 on). The derived integer tensors are cached in `~/.cache/hzip` (`model.derived_tensors`,
  sha256-checked; key includes a hash of the derivation code). The GPU coder path uses
  `kernels.freqs_lookup` (no CDF materialized); `freqs_cdf`/`step_cdf` remain as the reference. Never introduce a float op whose rounding matters there.
  Every change must keep `tests/test_portable.py`, `tests/test_intops.py` and
  `tests/test_portable_codec.py` passing (GPU == CPU). Design: `docs/PORTABILITY.md`.
- `llm_compressor/core.py`: `OptimizedLLMCompressor`. Loads the model, quantizes logits ("grid snap"), and
  runs the serial token-by-token encode and decode with `constriction` RangeEncoder/Decoder.
- `llm_compressor/hybrid.py`: `HybridCompressor`. Splits input into 2048-*byte* blocks, routes each through
  the Scout (zstd-1 ratio > threshold sends it to zstd-19), and writes a container of
  `>BII` headers (flag, length, token count) followed by each payload.
- `llm_compressor/cli.py`: `llm-zip compress|decompress`. The README's `compress.py`/`decompress.py` do
  not exist.
- `news_2025.txt`: the post-cutoff news test set (14.5 KB).

## Known gaps between the code and the paper

- The paper describes 2048-*token* segments, context grafting and parallel/batched encode. The code uses
  2048-*byte* blocks (about 450 tokens), has no grafting, and is fully serial (batch size 1).
- The paper's lower Scout threshold (τ_min = 1.05) is not implemented. Only the upper threshold is.
- The code defaults to `Meta-Llama-3.1-8B-Instruct`. The paper says Llama-3-8B-Instruct.
- A UTF-8 character split across a block boundary makes that block fail to decode, so it silently falls
  back to zstd.

## Invariants (do not break)

1. **Round-trip must be bit-exact.** Every change to the codec needs a test that compresses, decompresses
   and compares bytes (not strings). Test inputs must include non-ASCII text, an empty file, a 1-byte file
   and a binary file.
2. **The encoder and decoder must compute identical probability tables.** Any change to model, dtype,
   batch shape, kernels, quantization or CDF construction must keep them in lockstep. Logit rounding
   alone does *not* guarantee this: values near a rounding boundary can still flip. Prefer designs where
   both sides run the exact same computation.
3. **The container format is versioned.** Any format change bumps a version byte in the header, and
   archives record the model id/revision and codec parameters they were made with.
4. **v2 determinism rules.** Encode and decode run the same `LockstepLM` step. Anything that changes the
   logits (dtype, batch, seg_len, kernels, execution-mode family) must be in the header or fingerprint.
   Never use `torch.compile(mode="max-autotune")`: timing-based kernel choice can differ between
   processes. Hub kernels are disabled (`USE_HUB_KERNELS=NO`). Triton kernels pin their compile
   options (e.g. `enable_fp_fusion=False`) and put the Triton version in the fingerprint. Verify any
   engine change with `bench/xproc_check.py` (compress and decompress in separate processes) and add
   the variant to `V2_VARIANTS` in `tests/test_roundtrip.py`. Kernel-selecting global flags are pinned
   by `engine.pinned_numerics()`: add any new one there and to `bench/determinism.py`.
6. **Divergence is detected, never silent.** Decoding checks the rANS end state per lane and a CRC
   per run (`IntegrityError`); v3 headers carry a stack hash (`StackMismatchError`). Keep both
   checks on every decode path.
5. **Report BPC on unseen text** (`news_2025.txt` plus any newer corpora) alongside alice29. Memorized
   text flatters large models.

## Environment

- 2x NVIDIA RTX 6000 Ada (48 GB each). **Use a GPU only if it is idle**; never touch one that has
  another process on it. Every GPU entry point calls `claim_idle_gpu()` (`hzip/gpu.py`; never set `HZIP_IGNORE_GPU_GUARD` here) before importing
  torch.
- `.venv`: Python 3.12, torch 2.16 + transformers 5.x, for new work. `.venv-v1`: transformers 4.57, to
  run the original `llm_compressor/` unchanged (its `StaticCache` call uses the 4.x API). Pins are in
  `bench/requirements*.txt`.
- Models are cached locally (Llama-3.1-8B/-Instruct, Llama-3.2-1B/3B-Instruct, Qwen2.5/Qwen3, Gemma-2,
  Mistral). Use `HF_HUB_OFFLINE=1`. The v1 default id `meta-llama/Meta-Llama-3.1-8B-Instruct` is now
  `meta-llama/Llama-3.1-8B-Instruct`.

## Commands

```bash
python bench/fetch_corpora.py                       # corpora -> bench/data (gitignored)
.venv/bin/python bench/run.py --codec zstd-19 xz-9e brotli-11
HF_HUB_OFFLINE=1 .venv-v1/bin/python bench/run.py --codec hybrid-v1 --files unseen/news_2025.txt
python bench/report.py                              # Markdown table from bench/results/results.jsonl
.venv/bin/python -m pytest -q tests/                # CPU round-trips; RUN_GPU=1 adds GPU codecs
HF_HUB_OFFLINE=1 .venv-v1/bin/python bench/profile_v1.py
```

New codecs go in `bench/adapters.py` (a bytes -> bytes interface). Baseline numbers and findings are in
`bench/BASELINE.md`.

## Conventions

- Keep the paper's baseline path working: it is needed to reproduce the published numbers.
- Benchmarks report bytes in/out, BPC (= 8 · out / in), compress MB/s, decompress MB/s, peak VRAM, GPU
  model and round-trip OK.
