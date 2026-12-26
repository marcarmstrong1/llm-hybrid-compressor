# hzip: lossless compression with a language model

[![arXiv](https://img.shields.io/badge/arXiv-2603.25526-b31b1b.svg)](https://arxiv.org/abs/2603.25526)
[![IntelliSys 2026](https://img.shields.io/badge/IntelliSys-2026-blue.svg)](https://arxiv.org/abs/2603.25526)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Text the model has never seen, stored at 0.74–1.0 bits per byte: 2.4–3.5x smaller than brotli, xz
or zstd.** A language model predicts every next token and an entropy coder (rANS) stores what actually
came next in about −log₂ p bits. Everything the model is no good at (binary, logs, noise) is routed
to zstd, so the output is never much worse than zstd and usually far better.

This is v2 of the system from our IntelliSys 2026 paper. That version was state of the art on
compression but ran at ~170 B/s. **v2 runs at 80–150 KB/s on one GPU: 350–800x faster, depending on preset and direction.** With the
same model size it also compresses slightly better (0.744 vs 0.746 bits per byte on the paper's own
test).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/frontier-dark.svg">
  <img alt="Bits per byte vs throughput on unseen December 2026 arXiv text: hzip presets sit at 0.80–0.99 bits per byte between 7 and 139 KB/s; ts_zip at 1.19 and 604 KB/s; the paper's v1 at 0.97 and 0.19 KB/s; brotli, xz and zstd at 2.34–2.42." src="docs/frontier-light.svg">
</picture>

## Quick start

```bash
pip install -e .                      # Linux + NVIDIA GPU, Python ≥ 3.10
hzip compress notes.txt               # -> notes.txt.hz
hzip decompress notes.txt.hz          # -> notes.txt, byte for byte
```

```python
import hzip
blob = hzip.compress(open("book.txt", "rb").read(), preset="balanced")
assert hzip.decompress(blob) == open("book.txt", "rb").read()
```

Three presets trade speed for size. All of them are base models from the Hugging Face Hub, downloaded
on first use (the Llama models need an accepted license and `huggingface-cli login`):

| preset | model | VRAM | unseen arXiv text | speed |
|---|---|---:|---:|---:|
| `fast` | Qwen2.5-0.5B | ~5 GB | 0.99 bits/byte | ~140 KB/s |
| `balanced` (default) | Llama-3.2-1B | ~12 GB | 0.93 bits/byte | ~85 KB/s |
| `max` | Llama-3.1-8B | ~31 GB | 0.80 bits/byte | ~7 KB/s |

## Results

All numbers were measured on one RTX 6000 Ada with this repo's harness (`bench/`). Bits per byte,
lower is better; speed is the slower of compress and decompress (hzip runs both at the same speed).

**Text written after the models' training data** (the honest test: a model cannot have memorized it):

| | news, Dec 2025 (14.5 KB) | arXiv abstracts, Dec 2026 (1.38 MB) |
|---|---:|---:|
| **hzip `max`** | **0.744** | **0.800** |
| **hzip `balanced`** | 0.819 | 0.930 |
| **hzip `fast`** | 0.943 | 0.994 |
| ts_zip (Bellard, RWKV-169M) | 0.938 | 1.185 |
| paper v1 | 0.746 | 0.967 (32 KB slice; failed to round-trip) |
| brotli -11 | 2.625 | 2.340 |
| xz -9e | 3.326 | 2.386 |
| zstd -19 | 3.300 | 2.415 |

**enwik8 (100 MB Wikipedia dump):** hzip `fast` reaches **0.902 bits/byte** at 95 KB/s and round-trips
byte for byte. Published figures for comparison: Nacrith 0.939, ts_zip 1.106 (reproduced here
exactly), cmix ≈1.17. Every LLM here has seen Wikipedia in training, so treat enwik8 as a speed and
scale test and the table above as the compression test.

**Speed in context:** ts_zip is 4–8.5x faster than `fast` on large files, at 16–27% larger output.
Among transformer-based arithmetic-coding compressors, `fast` is faster than the best published 2026
results we found for the same model and batch size. Full comparison, caveats and sources: [`bench/SOTA.md`](bench/SOTA.md).

## Built to be trusted with your data

A neural compressor is only useful if decompression *always* works. hzip treats that as the core
requirement:

- **Encoder and decoder run the identical computation.** Both sides execute the same batched GPU step,
  so the probabilities match bit for bit. No rounding tricks that work "most of the time".
- **Every divergence is detected.** A correct rANS decode must end each lane in its starting state, a
  free integrity check on every segment, backed by CRC32s per run and per file. You get an error and
  no output, never silently wrong bytes.
- **Tested under stress.** Archives are byte-identical across repeated runs, fresh processes, a
  fragmented GPU allocator, heavy concurrent GPU load and host programs changing PyTorch's precision
  flags (`bench/determinism.py`). The full 100 MB enwik8 round-trips, recompresses to the identical
  archive, and an archive written on one GPU decodes on another of the same model.
- **Self-describing archives.** The model, engine settings and a hash of the software stack are in the
  header; `hzip decompress` configures itself, and `hzip info --check-stack` tells you whether this
  machine can decode a file.

For comparison: on full enwik8, on both GPUs of this machine, ts_zip produced a different archive on
each run and decoded correctly in 2 of 9 attempts (log: [`bench/tszip_determinism.json`](bench/tszip_determinism.json)).
We have not determined the cause and have seen it on only one machine and driver. It shows how easily neural
compression breaks.

### The limit, stated plainly

Archives decode on the **same GPU model and software stack** that wrote them (torch, CUDA,
transformers, triton). A different stack is refused with a clear message. This makes hzip a fit for
archival inside a controlled environment (pin your dependencies), not yet a portable interchange
format. Cross-hardware determinism is the next milestone.

## How it got hundreds of times faster

The paper's version coded one token at a time with an 8B model. v2:

1. **Lockstep batching.** The text is split into 256–2048-token segments, and 64–256 of them advance
   together, one token per step, through one forward pass. Encode and decode run the same schedule.
2. **Interleaved rANS on the GPU.** One word stream per batch, with decoding entirely on the device
   and no host sync per token.
3. **One CUDA graph per step**, a **fused Triton kernel** from logits straight to coder lookups, and
   **attention-length bucketing** so early tokens don't read an empty cache.
4. **Small base models.** Base checkpoints compress about 10% better than instruct ones. Speed is set
   by KV-cache size more than by parameter count.

Profiling, ablations and every measurement are in [`tasks.md`](tasks.md) and `bench/`.

## Command line

```bash
hzip compress FILE [-o OUT] [-p fast|balanced|max] [--verify] [-f]   # FILE "-" reads stdin
hzip decompress FILE.hz [-o OUT] [--allow-stack-mismatch]
hzip info FILE.hz [--check-stack]
hzip bench FILE [-p PRESET]                                           # speed + size, in memory
tar c docs/ | hzip compress - > docs.tar.hz
```

`--verify` decodes everything while compressing (2x slower) and stores anything that does not
reproduce with zstd instead. Large inputs are processed in independent 16 MB frames, so memory stays
bounded. By default hzip uses a GPU only if it is idle and exits with code 2 otherwise
(`HZIP_IGNORE_GPU_GUARD=1` on dedicated machines).

## Reproducing the paper (v1)

The original code is kept unchanged in `llm_compressor/` (`llm-zip` CLI). It needs transformers 4.x
and `constriction` (`bench/requirements-v1.txt`):

```bash
python -m venv .venv-v1 && .venv-v1/bin/pip install -r bench/requirements-v1.txt
HF_HUB_OFFLINE=1 .venv-v1/bin/python bench/run.py --codec hybrid-v1 --files unseen/news_2025.txt
```

`news_2025.txt` reproduces the paper's 1,356 bytes / 0.746 bits per byte exactly. Our reproduction also
found that the zstd-19 baseline reported in the paper is optimistic (we measure 2.42x, not 3.10x, so
the real gap is larger) and two v1 bugs fixed in v2 (see `bench/BASELINE.md`).

## Development

```bash
python bench/fetch_corpora.py         # benchmark corpora -> bench/data
pytest -q tests/                      # CPU tests; RUN_GPU=1 adds the GPU suite
python bench/pareto.py                # speed vs size across models and batch sizes
python bench/plot_frontier.py         # regenerate the chart above
```

## Citation

```bibtex
@inproceedings{armstrong2026hybridneural,
  title     = {Investigating the Fundamental Limit: A Feasibility Study of Hybrid-Neural Archival},
  author    = {Armstrong, Marcus and others},
  booktitle = {Intelligent Systems Conference (IntelliSys)},
  year      = {2026},
  eprint    = {2603.25526},
  archivePrefix = {arXiv}
}
```

## License

MIT, see [LICENSE](LICENSE). The models hzip downloads have their own licenses (Llama 3.1/3.2 Community License; Qwen2.5-0.5B: Apache 2.0).
