# State of the art check (2026-12-25)

Question: is Hybrid-LLM v2 (`hzip`) still state of the art, and is a follow-up paper justified?

## Measured head to head on this machine

One RTX 6000 Ada (GPU 0, idle), same files, same harness (`bench/run.py`, tag `sota`; hzip rows from
`sweep-p3` / `large-p3` and the CLI run below). Throughput = min(compress, decompress).

| file | ts_zip (RWKV 169M) | hzip `fast` (Qwen2.5-0.5B) | hzip `balanced` (Llama-3.2-1B) | brotli-11 |
|---|---:|---:|---:|---:|
| news_2025 (14.5 KB, unseen) | 0.938 BPC, 8 KB/s | 0.943, 10 KB/s¹ | **0.819**, 7 KB/s¹ | 2.625 |
| arXiv Dec-2026 (1.38 MB, unseen) | 1.185, **604 KB/s** | 0.994, 139 KB/s | **0.930**, 81 KB/s | 2.340 |
| enwik8 first 1 MB | 1.115, 459 KB/s | 0.935, 69 KB/s | **0.808**, 75 KB/s | 2.248 |
| enwik8 first 10 MB | 1.146, 689 KB/s | 0.919, 82 KB/s² | **0.772**, 45 KB/s² | 2.164 |
| enwik8 (100 MB) | 1.106 (matches the published 13,825,741 B), ~668 KB/s, **2 of 9 decodes correct** | **0.902**, 95 KB/s, round trip OK on both GPUs, archive reproducible | – | – |

¹ Tiny files cannot fill the batch (ts_zip is slow there too). ² B=1024 / B=512 runs. hzip speed
varies with the auto-chosen segment length (see item 4 at the end).

**ts_zip reproducibility** (`bench/tszip_determinism.json`): on full enwik8, two compressions
of the same input gave different archives (on both GPUs), and only 2 of 9 decodes were correct, on
either GPU, including an archive made on GPU 0 and decoded on GPU 1. Failures started at
different bytes on each attempt (as early as byte 4,466). This happened with both the current CUDA 12
cuBLAS (12.9) and an early-2024 one (12.3), on driver 595.99. The four smaller files round-tripped.
The cause (ts_zip's own kernels or this driver/GPU) is unknown. ts_zip advertises results that do not
depend on the GPU, and on this machine it was not reproducible even on one GPU. Reproduced on a
second GPU of the same model; still one machine and one driver, so report it carefully.

hzip is byte-identical across repeated runs and processes, and round-trips the 100 MB file. The
archive made on GPU 0 also decodes correctly on GPU 1 (same card model and stack).
(`bench/determinism.py` has the controlled study; the integrity checks catch divergence.)

## Yan et al. (arXiv 2611.05871) rerun on this machine (2026-12-26)

Their public code (github.com/Angie-Yan/LLM-based-Data-Compression, commit 1dba115, no license file)
ran in an isolated venv with their pins (torch 2.5.1+cu121, transformers 4.46.3, Triton 3.1). Setup:
MSMC+AC with n=1 (backbone only, their densest mode), FP16, B=256, batch-invariant attention and linear
kernels on. Encode and decode ran in **separate processes** on GPU 1, and every output matched its
input byte for byte. At n=1 the MSMC heads are loaded but never used (only the base LM head predicts),
so an all-zero placeholder head file stood in for their unreleased trained heads. Speeds are their
own reported timings (model load excluded, as in ours). hzip: Qwen2.5-0.5B base, B=256,
`graph/triton/bucket128`, GPU 0.

| file | Yan, Instruct (paper setup) | Yan, base | Yan, base, `--kv_sink 4` | hzip `fast` (paper Scout) | hzip `fast`, Scout upper threshold off |
|---|---:|---:|---:|---:|---:|
| arXiv Dec-2026 (1.38 MB) | 1.087, 70 / 42 KB/s | 1.084, 71 / 42 | 1.002, 70 / 42 | 0.994, 136 / 144 | **0.994, 136 / 153** |
| enwik8 first 1 MB | 0.905, 55 / 33 | 0.884, 55 / 33 | – (no overflow) | 0.935, 69 / 69 | **0.862, 108 / 114** |
| enwik8 first 10 MB | 1.380, 40 / 26 | 1.300, 41 / 26 | **0.881**, 41 / 26 | 0.919, 82 / 85 | 0.892, 80 / 86 |

(encode / decode KB/s)

- Their defaults (`kv_sink 0`) drop the first tokens when a stream overflows its 1024-token context,
  which wrecks BPC on long streams (1.30 on 10 MB). With 4 sink tokens, their own option, they match
  their published 10 MB figure (0.81 on Simple Wikipedia; 0.88 here on enwik8).
- With sinks, Yan is 1% denser on enwik8_10M (a sliding window keeps more context than hzip's
  2048-token segment restarts). hzip is denser on arXiv and enwik8_1M, and **2–3.6x faster to decode**
  on every file.
- Their encode-only speed (70 KB/s on 1.38 MB) is close to their published 81 KB/s on an H100. Their
  decode is 1.7x slower than their encode; hzip's decode is as fast as its encode.
- **Our own finding:** the paper's Scout upper threshold (zstd-1 ratio > 3.0 → zstd-19) hurts hzip on
  markup-heavy text. On enwik8_1M it sends 57 KB to zstd at ~1.6 bpb and splits the LLM part into 15
  runs that each restart context. Turning it off gives 8% smaller output and 58% more speed there.
  Not yet the default: repetitive inputs (logs) need checking first.

## Published systems (not rerun here)

| system | model | reported | speed | notes |
|---|---|---|---|---|
| Invocation Bottleneck (Yan et al., arXiv 2611.05871, Nov 2026) | Qwen2.5-0.5B, B=256, H100 | Wiki 0.88, Code 0.58 bpb | MSMC+AC n=1: 81 KB/s enc / 43 KB/s dec | Lockstep B streams, GPU-side coding, **batch-invariant kernels** (encoder and decoder match across shapes). Rerun here: see above |
| High-Throughput LLM Compression (Adams et al., arXiv 2610.17586, Oct 2026) | Qwen2.5-0.5B, A100 | text8 ratio ~7.05 (≈1.13 bpb) | ~35 KB/s compress (headline 181 KB/s); no decode figure | Inconsistent tables; determinism not addressed |
| Nacrith (Tacconelli, arXiv 2602.19626, Feb 2026) | SmolLM2-135M + n-gram mixing | enwik8 0.939, alice29 0.918 | ~20–30 tokens/s (GTX 1050 Ti) | Same-stack determinism |
| TurboNacrith (Tacconelli, Nacrith's successor, Dec 2026) | SmolLM2-135M, integer | enwik8 0.898 (100 MB), alice29 0.944 | 14–24 / 4–8.5 KB/s (RTX 5060) | **Portable** (integer, Vulkan/CPU). Rerun here: [`portable_h2h`](portable_h2h/README.md) |
| Taco (Oct 2026, alpha) | GPT-2 124M, integer | alice29 2.05 | 85–129 / 26–31 KB/s (RTX 3060 laptop) | **Portable** (7 backends). Rerun here: [`portable_h2h`](portable_h2h/README.md) |
| ts_zip (Bellard, 2024) | RWKV 169M q8 | enwik8 1.106, enwik9 1.084 | "up to 1 MB/s" (RTX 4090) | See the measurements above |
| cmix / nncp (LTCB) | online-trained | enwik8 ≈1.17–1.19 (as cited by Nacrith) | very slow | |

## Assessment

- **Density:** on enwik8, `fast` (0.902) is level with TurboNacrith (0.898, published) and ahead of
  Nacrith (0.939) and ts_zip (1.106). `balanced`/`max` go lower (0.77 / ~0.61 on enwik8 prefixes). Caveat:
  Wikipedia is in all of these models' training data, so the **unseen** sets (news, arXiv 2026) are the
  fair comparison. On arXiv, hzip beats ts_zip by 16% (`fast`) and 22% (`balanced`). On news, `fast`
  ties ts_zip (0.943 vs 0.938) and `balanced` is 13% better.
- **Speed:** on files of 1 MB and up, ts_zip is 4–8.5x faster at 16–27% worse BPC (on 14.5 KB, hzip
  `fast` is slightly faster). Among transformer-based arithmetic-coding
  systems, hzip `fast` (139–157 KB/s on an RTX 6000 Ada) is faster than the best published 2026 numbers
  for the same model and batch (81 / 43 KB/s on an H100).
- **Reliability:** hzip's measured same-machine determinism plus divergence detection is a real
  differentiator against ts_zip as measured here. It does not offer portability across machines; the
  Nov 2026 paper's batch-invariant kernels are the route to that.
- **Not novel on its own:** lockstep batched streams with GPU-side coding also appear in the Nov 2026
  paper.

## Portable compressors and related work (checked 2026-12-27)

Measured head to head ([`portable_h2h`](portable_h2h/README.md)): hzip `portable` is the densest
portable compressor on unseen text (arXiv 0.930 vs TurboNacrith 1.096 and Taco 1.344), and Taco decodes
about 4x faster (169 vs 44 KB/s). Bit-exact integer LLM inference across hardware is itself established
work: Ballé et al. (ICLR 2019, integer networks for compression), BitExact LLM (arXiv 2612.14014, int8
limbs and power-of-two scales, close to hzint-1), SamePath (arXiv 2612.11575, NVIDIA and AMD), DetLLM
(NeurIPS 2026 workshop) and tritify (arXiv 2611.13730).

**Final decision (2026-12-28):** no follow-up paper or technical report. The systems idea is covered by
the work above, and the codec result (densest portable compressor, not the fastest) is documented here
and in the README.

**Earlier paper verdict (superseded):** a follow-up is defensible if framed as (1) the Pareto frontier for practical LLM
archival (the fastest transformer AC system measured; `balanced`/`max` denser than ts_zip on every
  file, `fast` on all but the 14.5 KB news file); (2) a determinism
and integrity study, with the free rANS end-state check, the hidden global-flag and CUDA-graph
hazards, and the ts_zip reproducibility failure; (3) the v1 reproduction findings. It is **not**
defensible as "fastest LLM compressor" (ts_zip) or as "first batched LLM compressor".

## To strengthen before writing
1. ~~Confirm the ts_zip failure on another GPU~~ (done: reproduced on GPU 1). A different machine or
   driver would still help.
2. ~~Run the Nov 2026 paper's public code on this GPU on the same files~~ (done, see above).
3. Portable archives: see `docs/PORTABILITY.md` (integer-only inference is the proposed route;
   Yan et al.'s batch-invariant float kernels only cover batch shape on one GPU architecture).
4. Tune the throughput for large files (a segment cap around 1024 under 16 MB frames; enwik8 ran at
   95 KB/s against 139 on 1.4 MB).
