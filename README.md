# Hybrid-LLM: lossless text compression with a language model

A language model predicts each next token; an entropy coder (rANS) stores the actual token in about
−log₂ p bits. A CPU "Scout" sends anything that is not text-like (binary, logs, noise) to zstd. On
text the model has never seen, the result is **2.5–3x smaller than brotli-11 / xz -9e**.

This repository contains:

- **`hzip`** (v2): batched, GPU-resident, ~500x faster than the original. Use this.
- **`llm_compressor`** (v1): the code for the paper *"Investigating the Fundamental Limit: A Feasibility
  Study of Hybrid-Neural Archival"* (IntelliSys 2026, [arXiv:2603.25526](https://arxiv.org/abs/2603.25526)),
  kept unchanged so the published numbers can be reproduced.

## Results

Unseen text (written after the models' training data), one RTX 6000 Ada. Bits per byte (BPC, lower is
better) and throughput; v2 compress and decompress run at the same speed.

| codec | news_2025 (14.5 KB) | arXiv Dec-2026 (1.38 MB) | enwik8 first 1 MB | speed |
|---|---:|---:|---:|---:|
| **hzip `max`** (Llama-3.1-8B) | **0.744** | **0.800** | **0.613** | ~7 KB/s |
| **hzip `balanced`** (Llama-3.2-1B) | 0.819 | 0.930 | 0.808 | ~85 KB/s |
| **hzip `fast`** (Qwen2.5-0.5B) | 0.943 | 0.994 | 0.935 | ~140 KB/s |
| v1 / paper (Llama-3.1-8B-Instruct) | 0.746 | – | – | 0.17 KB/s |
| brotli-11 | 2.625 | 2.340 | 2.248 | 0.6 MB/s compress |
| xz -9e | 3.326 | 2.386 | 2.326 | 3 MB/s compress |
| zstd -19 | 3.300 | 2.415 | 2.401 | 4 MB/s compress |

On the first 10 MB of enwik8, `balanced` at batch 512 reaches 0.772 BPC (brotli-11: 2.164). Speeds are
for inputs of about 1 MB and up: a short file cannot fill the batch. More configurations:
`python bench/pareto.py`; method and findings: `tasks.md`, `bench/BASELINE.md`.

## Install

Linux, an NVIDIA GPU (8 GB is enough for `fast`/`balanced`, ~32 GB for `max`), Python ≥ 3.10.

```bash
git clone https://github.com/marcarmstrong1/llm-hybrid-compressor.git
cd llm-hybrid-compressor
pip install -e .            # torch, transformers 5.x, triton, zstd
```

Models are downloaded from the Hugging Face Hub on first use (the Llama models need an accepted
license and `huggingface-cli login`).

## Usage

```bash
hzip compress notes.txt                 # -> notes.txt.hz   (preset: balanced)
hzip compress -p max book.txt -o book.hz
hzip decompress notes.txt.hz            # -> notes.txt      (settings are read from the archive)
hzip info notes.txt.hz --check-stack    # model, settings, and whether this machine can decode it
hzip bench corpus.txt -p fast           # compress + decompress in memory, report speed and BPC
tar c docs/ | hzip compress - > docs.tar.hz
```

```python
import hzip
blob = hzip.compress(data, preset="balanced")   # bytes -> bytes
assert hzip.decompress(blob) == data
```

Options: `--verify` decodes every batch while compressing (2x slower compress) and stores anything that
does not reproduce with zstd instead. `-f` overwrites. Exit code 2 means no idle GPU was available.

## Important: archives are tied to the machine's software stack

Decoding recomputes the model's predictions, and they have to match the encoder's **bit for bit**.
That holds on the same GPU model with the same torch / CUDA / transformers / triton versions; the
archive records a hash of all of these. In practice:

- Compress and decompress on the same machine and environment (or an identical one). Pin your
  dependencies (`bench/requirements.txt` is the tested set).
- A different stack is refused with a clear error (`--allow-stack-mismatch` tries anyway).
- A divergence is **always detected** (an rANS end-state check per batch lane plus CRC32s), so you get
  an error, never silently wrong bytes, and partial output is deleted.
- This is an archival tool for a controlled environment, not yet a portable interchange format.
  Cross-hardware determinism is future work.

The determinism study (`bench/determinism.py`) found archives byte-identical across repeated runs,
fresh processes, a fragmented allocator, heavy concurrent GPU load and host-side changes to PyTorch's
precision flags (which the engine pins while it runs).

## GPU etiquette

By default `hzip` uses a GPU only if it is **idle** (no other processes, < 1 GiB used, < 10%
utilization) and exits with code 2 otherwise. On a dedicated machine set `HZIP_IGNORE_GPU_GUARD=1`.

## How v2 is fast

The original coded one token at a time (~100–250 B/s). v2:

1. Splits text into 256–2048-token segments and runs **B = 64–256 segments in lockstep** on one GPU,
   with encode and decode executing the *identical* batched computation (so no logit rounding is
   needed).
2. Uses **interleaved rANS** (one word stream per batch) with decoding entirely on the GPU.
3. Replays each step as a **CUDA graph**, with a **fused Triton kernel** going straight from logits to
   the coder's lookup, and **attention-length bucketing** so early steps do not read the empty cache.
4. Uses small **base** models (about 10% better than instruct versions for compression).

Archive format: `hzip/stream.py` (frames) and `llm_compressor/v2/container.py` (per-frame container).

## Reproducing the paper (v1)

v1 needs transformers 4.x and `constriction` (see `bench/requirements-v1.txt`):

```bash
python -m venv .venv-v1 && .venv-v1/bin/pip install -r bench/requirements-v1.txt
HF_HUB_OFFLINE=1 .venv-v1/bin/python bench/run.py --codec hybrid-v1 --files unseen/news_2025.txt
llm-zip compress input.txt archive.llm      # the original CLI
```

`news_2025.txt` reproduces the paper's 1,356 bytes / 0.746 BPC exactly. Known v1 issues (fixed in v2):
tokenizer space clean-up is lossy on some text, and UTF-8 characters split at a 2 KB block boundary
are corrupted. See `bench/BASELINE.md`.

## Development

```bash
python bench/fetch_corpora.py                 # benchmark corpora -> bench/data
pytest -q tests/                              # CPU tests; RUN_GPU=1 adds the GPU tests
python bench/run.py --codec hybrid-v2 --mode graph --cdf triton --attn-bucket 128 --model meta-llama/Llama-3.2-1B --batch 256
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

MIT.
