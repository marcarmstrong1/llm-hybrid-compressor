# hzip: text compression with a language model, 2.5–3x smaller than zstd

[![arXiv](https://img.shields.io/badge/arXiv-2603.25526-b31b1b.svg)](https://arxiv.org/abs/2603.25526)
[![IntelliSys 2026](https://img.shields.io/badge/IntelliSys-2026-blue.svg)](https://doi.org/10.1007/978-3-032-32729-1_2)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![tests](https://github.com/marcarmstrong1/llm-hybrid-compressor/actions/workflows/tests.yml/badge.svg)](https://github.com/marcarmstrong1/llm-hybrid-compressor/actions/workflows/tests.yml)

```console
$ hzip compress arxiv_2026_12.txt
hzip: 1,383,147 -> 160,821 bytes (0.930 bits/byte, 8.60x) in 25.2s (54.8 KB/s) -> arxiv_2026_12.txt.hz
$ hzip decompress arxiv_2026_12.txt.hz     # on any GPU or CPU: the same bytes back
```

That file is 1.38 MB of arXiv abstracts written in December 2026, after every model here was trained,
so none of them can have memorized it. zstd -19 shrinks it 3.3x, and xz and brotli do about the same.
**hzip shrinks it 8.6x, and every byte comes back exactly as it was, on any machine.**

- **Much smaller.** 0.80–0.99 bits per byte on unseen English text, against 2.3–2.4 for zstd, xz and
  brotli. It is also denser than the other neural compressors we could run on the same files
  ([comparison](#how-it-compares)).
- **Fast enough to use.** 50–140 KB/s on one GPU, in both directions: 250–750x faster than the
  research version in our paper, and it compresses slightly better.
- **Never silently wrong.** Every segment carries a free integrity check, plus CRCs per run and per
  file. If something can't be decoded exactly, you get an error, never different bytes.
- **Archives that decode anywhere** (the default). An all-integer model gives the same probabilities
  bit for bit on any GPU or CPU, so an archive made on one machine decodes on another: tested across
  A100, L4, T4, RTX 6000 Ada and x86 CPUs, and different PyTorch, CUDA and Triton versions. Taco and
  TurboNacrith do this too; hzip is the densest of the three ([head to head](#portable-compressors)).
- **Safe on any input.** Binary, logs and noise are detected and handed to zstd, so the output is never
  much bigger than zstd's.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/frontier-dark.svg">
  <img alt="Bits per byte vs throughput on unseen December 2026 arXiv text: hzip presets sit at 0.80–0.99 bits per byte between 7 and 139 KB/s, with the portable integer presets at 0.93 and 51 KB/s and at 0.99 and 100 KB/s; the portable TurboNacrith at 1.10 and 16 KB/s and Taco at 1.34 and 169 KB/s; ts_zip at 1.19 and 604 KB/s; the paper's v1 at 0.97 and 0.19 KB/s; brotli, xz and zstd at 2.34–2.42." src="docs/frontier-light.svg">
</picture>

## Install

```bash
pip install git+https://github.com/marcarmstrong1/llm-hybrid-compressor@v0.4.1   # latest release
```

You need Python 3.10+ and PyTorch. For useful speed you need an NVIDIA GPU (a T4 or newer); the
portable presets also run on a CPU, slowly. Models download from the Hugging Face Hub on first use
(1–16 GB, cached).

The default model, Llama-3.2-1B, is gated: accept its license once at
[huggingface.co/meta-llama/Llama-3.2-1B](https://huggingface.co/meta-llama/Llama-3.2-1B) and run
`hf auth login`. To skip that, use `-p portable-fast` (Qwen2.5-0.5B: no login, 2x faster, ~7% larger
output). If a download is refused, hzip says which of these applies.

## Use it

```bash
hzip compress notes.txt                  # -> notes.txt.hz (portable: decodes anywhere)
hzip decompress notes.txt.hz             # -> notes.txt, byte for byte
hzip compress -p portable-fast log.txt   # pick a preset (hzip presets lists them)
tar c docs/ | hzip compress - > docs.tar.hz
```

```python
import hzip

data = open("book.txt", "rb").read()
blob = hzip.compress(data)              # default preset: "portable"
assert hzip.decompress(blob) == data    # the archive records its settings; no options needed
```

## Pick a preset

| preset | model | GPU memory | unseen arXiv text | speed (one RTX 6000 Ada) | decodes on |
|---|---|---:|---:|---:|---|
| `portable` (default) | Llama-3.2-1B, integer | ~16 GB | 0.93 bits/byte | ~55 KB/s | **any GPU or CPU** |
| `portable-fast` | Qwen2.5-0.5B, integer | ~7 GB | 0.99 bits/byte | ~100 KB/s | **any GPU or CPU** |
| `fast` | Qwen2.5-0.5B | ~5 GB | 0.99 bits/byte | ~140 KB/s | same GPU model and software stack |
| `balanced` | Llama-3.2-1B | ~12 GB | 0.93 bits/byte | ~85 KB/s | same GPU model and software stack |
| `max` | Llama-3.1-8B | ~31 GB | 0.80 bits/byte | ~7 KB/s | same GPU model and software stack |

- **Almost always: a portable preset.** Its archives decode on any machine, now and after you upgrade.
  `portable` gives the best density; `portable-fast` is 2x faster, fits a smaller GPU and needs no Hub
  login.
- **Scratch data you'll read back on the same machine and software:** `fast` or `balanced` are faster.
  Their archives record the exact software stack that made them, and another stack refuses them.
- **The smallest possible output**, whatever the speed: `max` (same stack only).

Speeds are for large inputs. A file of a few KB can't fill the batch and runs slower. On a CPU,
`portable` works but is slow (tens to hundreds of bytes per second on a many-core x86 server): fine for reading an archive back, not for compressing
gigabytes.

## How it compares

Bits per byte, lower is better. Everything was measured on one RTX 6000 Ada with this repo's harness
(`bench/`). Speed is the slower of compress and decompress.

**Text written after the models were trained** (the honest test):

| | news, Dec 2025 (14.5 KB) | arXiv abstracts, Dec 2026 (1.38 MB) | speed on arXiv |
|---|---:|---:|---:|
| **hzip `max`** | **0.744** | **0.800** | 7 KB/s |
| **hzip `balanced`** | 0.819 | 0.930 | 81 KB/s |
| **hzip `portable`** (default) | 0.829 | 0.930 | 51 KB/s |
| **hzip `portable-fast`** | 0.952 | 0.994 | 100 KB/s |
| **hzip `fast`** | 0.943 | 0.994 | 139 KB/s |
| Yan et al. 2026 (Qwen2.5-0.5B, 4 sink tokens) | – | 1.002 | 42 KB/s |
| ts_zip (Bellard, RWKV-169M) | 0.938 | 1.185 | 604 KB/s |
| our paper's v1 (Llama-3-8B) | 0.746 | 0.967 (32 KB slice) | 0.19 KB/s |
| brotli -11 | 2.625 | 2.340 | 630 KB/s |
| xz -9e | 3.326 | 2.386 | 3.4 MB/s |
| zstd -19 | 3.300 | 2.415 | 3.9 MB/s |

### Portable compressors

Two other LLM compressors make archives that decode identically on different hardware. Run through
each tool's own command line on the same files and GPU (wall time, including start-up; every result
checked byte for byte), bits per byte and then compress / decompress KB/s:

| | news, Dec 2025 | arXiv, Dec 2026 | enwik8, first 1 MB | alice29 |
|---|---:|---:|---:|---:|
| **hzip `portable`** (Llama-3.2-1B) | **0.829** | **0.930** · 43 / 44 | **0.808** · 39 / 39 | 0.974 |
| **hzip `portable-fast`** (Qwen2.5-0.5B) | 0.952 | 0.994 · 79 / 81 | 0.935 · 42 / 42 | 1.140 |
| [TurboNacrith](https://github.com/robtacconelli/TurboNacrith) (SmolLM2-135M) | 1.024 | 1.096 · 65 / 16 | 0.847 · 52 / 12 | **0.960** |
| [Taco](https://github.com/tac0mania/taco) (GPT-2) | 1.055 | 1.344 · **524 / 169** | 1.225 · 386 / 89 | 2.048 |

hzip is about 15% smaller than TurboNacrith and 30% smaller than Taco on unseen arXiv text. Taco
decompresses about 4x faster than hzip, at 45% larger output. Versions, caveats and how to rerun it:
[`bench/portable_h2h`](bench/portable_h2h/README.md).

**enwik8 (100 MB of Wikipedia):** `fast` reaches **0.902 bits/byte** at 95 KB/s and round-trips byte
for byte. Published figures for comparison: TurboNacrith 0.898 (portable), Nacrith 0.939, ts_zip 1.106
(reproduced here exactly), cmix ≈1.17. Every LLM has seen Wikipedia in training, so treat enwik8 as a
speed and scale test, not a measure of compression on new text.

**Where others win:** ts_zip is 4–8x faster on large files, at 16–27% larger output. Taco is the
fastest portable compressor. TurboNacrith edges hzip on enwik8 and alice29, both of which its model
has seen. Classical codecs are thousands of times faster and need no GPU. hzip is the tool for when
size matters more than throughput. Full comparison, caveats and sources: [`bench/SOTA.md`](bench/SOTA.md).

## Built to be trusted with your data

A neural compressor is only useful if decompression *always* works.

- **Encoder and decoder run the identical computation.** Both execute the same batched step, so the
  probabilities match bit for bit. No rounding tricks that work "most of the time".
- **Every divergence is detected.** A correct rANS decode must end each lane in its starting state.
  That gives a free check on every segment, backed by CRC32s per run and per file.
- **Tested under stress.** Archives are byte-identical across repeated runs, fresh processes, a
  fragmented GPU allocator, heavy concurrent GPU load, and host programs changing PyTorch's precision
  flags (`bench/determinism.py`). The full 100 MB enwik8 round-trips, recompresses to the identical
  archive, and decodes on a second GPU.
- **Self-describing archives.** The model, its revision and the engine settings are in the header.
  `hzip decompress` configures itself, and `hzip info` shows what made a file.

For contrast: on full enwik8 on this machine, ts_zip produced a different archive on each run and
decoded correctly in 2 of 9 attempts (log: [`bench/tszip_determinism.json`](bench/tszip_determinism.json)).
We have seen this on one machine and driver only and don't know the cause. It shows how easily neural
compression breaks.

### Portable archives

The `fast`, `balanced` and `max` presets use bf16 GPU kernels. Floating-point results depend on the
order of operations, and that order changes with the GPU model and the CUDA, PyTorch and Triton
versions. Those archives therefore record the software stack that made them (library versions and GPU
model), and a machine with a different stack refuses them with a message naming the stack to install
(`hzip info --check-stack` tells you in advance).

The portable presets remove that limit, which is why they are the default. Their model runs
**entirely in integer arithmetic**, which is exact on every device:

- 16-bit weights and activations are split into int8 limbs, so they run on int8 tensor cores.
  RMSNorm, RoPE, softmax and SiLU use integer math and fixed tables, and the model ends in an integer
  probability table.
- The integer model is derived exactly from the bits of the Hugging Face checkpoint, so there is no
  converted model file to host. The archive records the checkpoint revision and a hash of the integer
  spec.
- It compresses **as well as the bf16 model**. On 300 KB of unseen arXiv, Llama-3.2-1B gives 0.9120
  bits/byte in both; Qwen2.5-0.5B gives 0.9686 vs 0.9687.
- Three code paths give the same bits: Ampere and newer GPUs use fused Triton kernels with int8
  tensor-core matmuls; Turing GPUs (T4) use Triton kernels without them (6.7x faster than the T4's
  CPU); CPUs use plain PyTorch.

Tested so far, all bit-exact:

| made on | decoded and re-encoded on | software on the decoding side |
|---|---|---|
| RTX 6000 Ada (sm89), x86 CPU | x86 CPU, RTX 6000 Ada | torch 2.16, CUDA 13.2, Triton 3.9 |
| x86 CPU (this repo's fixtures) | **A100 (sm80)** with the fused kernels, and Colab's x86 CPU | torch 2.14, CUDA 13.0, Triton 3.8, Python 3.13 |
| x86 CPU (this repo's fixtures) | **L4 (sm89)** with the fused kernels, and Colab's x86 CPU | torch 2.14, CUDA 13.0, Triton 3.8, Python 3.13 |
| x86 CPU (this repo's fixtures) | **T4 (sm75)** on the plain PyTorch path, and Colab's x86 CPU | torch 2.14, CUDA 13.0, Python 3.13 |
| x86 CPU (this repo's fixtures) | **T4 (sm75)** with its own Triton kernels (6.7× faster than its CPU), and Colab's x86 CPU | torch 2.14, CUDA 13.0, Triton 3.8, Python 3.13 |

Different GPU architectures, all three code paths, different torch, CUDA and Triton versions, and a
different Python all produced the same archives byte for byte (logs: [A100](bench/portability/colab_a100_2026-12-26.json),
[L4](bench/portability/colab_l4_2026-12-26.json), T4: [PyTorch path](bench/portability/colab_t4_2026-12-26.json), [Triton kernels](bench/portability/colab_t4_level1_2026-12-27.json)).
[`bench/colab_portable.ipynb`](bench/colab_portable.ipynb) runs the check on any machine; results from
other hardware (H100, consumer GPUs, Apple, Arm) are very welcome as issues.
Design notes: [`docs/PORTABILITY.md`](docs/PORTABILITY.md).

## Command line

```bash
hzip compress FILE [-o OUT] [-p PRESET] [--verify] [-f]                       # FILE "-" reads stdin
hzip decompress FILE.hz [-o OUT] [--allow-stack-mismatch]
hzip info FILE.hz [--check-stack]
hzip bench FILE [-p PRESET]                                                    # speed + size, in memory
hzip presets
```

- `--verify` decodes everything while compressing (2x slower) and stores anything that doesn't
  reproduce with zstd instead.
- Large inputs are processed in independent 16 MB frames, so memory stays bounded.
- hzip uses a GPU only if it is idle. With no idle GPU, the portable presets fall back to the CPU
  (same archive, much slower; hzip says so) and the bf16 presets exit with code 2. On a dedicated
  machine, set `HZIP_IGNORE_GPU_GUARD=1`.

## How it works

A language model gives a probability for every possible next token. An entropy coder stores the token
that actually came next in about −log₂ p bits, so a confident, correct prediction costs a fraction of
a bit. The decoder runs the same model, gets the same probabilities, and reads the tokens back. A fast
zstd "Scout" checks each block first, and anything that doesn't look like text goes to zstd -19.

The paper's version coded one token at a time with an 8B model, at ~170 B/s. Getting to ~100 KB/s took:

1. **Lockstep batching.** The text is split into 256–2048-token segments, and 64–256 of them advance
   together, one token per step, through one forward pass. Encode and decode run the same schedule,
   so decompression is as fast as compression.
2. **Interleaved rANS on the GPU.** One word stream per batch; decoding stays on the device, with no
   host sync per token.
3. **One CUDA graph per step**, a **fused Triton kernel** from logits straight to coder lookups, and
   **attention-length bucketing** so early tokens don't read an empty cache.
4. **Small base models.** Base checkpoints compress about 10% better than instruct ones. Speed depends
   more on KV-cache size than on parameter count, so a 0.5–1B base model is the sweet spot.

Profiling, ablations and every measurement are in [`tasks.md`](tasks.md) and `bench/`.

## Limitations

- **Practical speed needs a GPU.** On a CPU, hzip runs at roughly 100–200 bytes/s: fine for small
  files and for reading an archive back, not for bulk work. Even on a GPU, 1 GB takes 2–5 hours.
- **First use of a model is slow.** Building the portable integer model takes ~40 s once; it is then
  cached in `~/.cache/hzip` (3.3 GB for Llama-3.2-1B, checked by SHA-256 on every load) and later runs
  start in about a second. `HZIP_CACHE_DIR` moves the cache, `HZIP_NO_CACHE=1` turns it off.
- **Built for text.** The gains come from English-like text and code; binary data goes to zstd.
- **The bf16 presets are tied to their software stack.** Their archives record it; pin your
  dependencies, or use a portable preset.
- **Archives need the model.** Decoding downloads the exact checkpoint revision recorded in the
  archive from the Hugging Face Hub. For long-term storage, keep a copy of the model files
  (`~/.cache/huggingface`) next to your archives.
- **Young format.** The container is versioned and old versions stay readable, but this is research
  software: keep the originals of anything irreplaceable until you've verified the archive.

## Project status and known gaps

hzip is complete: the release is tested, and it is maintained for bug fixes. Bug reports, and results
from hardware we haven't tested, are welcome as issues. These are known and not planned; pull requests
are welcome:

- **Portable speed.** Attention's K/V-cache reads dominate the step at long context (about 8 GB per step
  at 1K tokens), so a split-K attention kernel is the next lever. Taco shows that 4x faster decoding is
  possible with a smaller model.
- **CPU speed.** The portable presets decode on any CPU, but at about 100–200 bytes/s (see
  Limitations); a fast CPU path would need its own int8 kernels.
- **Context carry.** Built and opt-in (`hzip.compress(data, carry=128)`: 1.7% smaller output on large
  files), but not the default: the shorter segments it needs cost 10–25% of the speed.
- **Llama-3.1-8B in the portable engine** (the `max` preset is bf16 only).
- **Hardware coverage.** Portable archives are verified on A100, L4, T4, RTX 6000 Ada and x86 CPUs.
  H100, Arm and Apple are untested: run [`bench/colab_portable.ipynb`](bench/colab_portable.ipynb) and
  open an issue with the result.
- **No PyPI package.** Install from GitHub as shown above.

---

## Research

hzip v2 continues *Investigating the Fundamental Limit: A Feasibility Study of Hybrid-Neural Archival*
(Armstrong, Qiu, Vo and Mukherjee, IntelliSys 2026, LNNS vol. 2077,
[doi:10.1007/978-3-032-32729-1_2](https://doi.org/10.1007/978-3-032-32729-1_2);
[arXiv:2603.25526](https://arxiv.org/abs/2603.25526)). The paper
showed LLM-based archival reaching 0.39 bits per character on alice29 and 0.75 on unseen news with
Llama-3-8B, at about 100–200 B/s. v2 keeps that compression at hundreds of times the speed, with exact,
checked decoding.

### Reproducing the paper (v1)

The original code is kept unchanged in `llm_compressor/` (`llm-zip` CLI). It needs transformers 4.x
and `constriction` (`bench/requirements-v1.txt`):

```bash
python -m venv .venv-v1 && .venv-v1/bin/pip install -r bench/requirements-v1.txt
HF_HUB_OFFLINE=1 .venv-v1/bin/python bench/run.py --codec hybrid-v1 --files unseen/news_2025.txt
```

`news_2025.txt` reproduces the paper's 1,356 bytes / 0.746 bits per byte exactly. The reproduction
also found:

- The paper's zstd-19 baseline was optimistic. We measure 2.42x, not 3.10x, so the real gap is larger.
- Two v1 bugs, both fixed in v2: tokenizer space cleanup, and UTF-8 characters split across block
  boundaries. Details: [`bench/BASELINE.md`](bench/BASELINE.md).

### Development

```bash
python bench/fetch_corpora.py         # benchmark corpora -> bench/data
pytest -q tests/                      # CPU tests; RUN_GPU=1 adds the GPU suite
python bench/pareto.py                # speed vs size across models and batch sizes
python bench/plot_frontier.py         # regenerate the chart above
```

Code layout and invariants for contributors: [`CLAUDE.md`](CLAUDE.md).

### Citation

If you use hzip, please cite the paper (GitHub's "Cite this repository" button gives the same entry):

```bibtex
@inproceedings{armstrong2027investigating,
  author    = {Armstrong, Marcus and Qiu, ZiWei and Vo, Huy Q. and Mukherjee, Arjun},
  title     = {Investigating the Fundamental Limit: A Feasibility Study of Hybrid-Neural Archival},
  booktitle = {Intelligent Systems and Applications: Proceedings of the 2026 Intelligent Systems Conference (IntelliSys), Volume 3},
  editor    = {Arai, Kohei and Lorenz, Pascal},
  series    = {Lecture Notes in Networks and Systems},
  volume    = {2077},
  pages     = {17--35},
  year      = {2027},
  publisher = {Springer Nature Switzerland},
  doi       = {10.1007/978-3-032-32729-1_2},
  isbn      = {978-3-032-32729-1}
}
```

Preprint: [arXiv:2603.25526](https://arxiv.org/abs/2603.25526).

## License

MIT, see [LICENSE](LICENSE). The models hzip downloads have their own licenses (Llama 3.1/3.2
Community License; Qwen2.5-0.5B: Apache 2.0).
