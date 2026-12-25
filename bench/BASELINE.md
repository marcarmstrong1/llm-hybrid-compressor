# Phase 0 baseline (2026-12-25)

Hardware: one RTX 6000 Ada (GPU 0; GPU 1 was busy with another job and left alone), 128-core host.
v1 = the unmodified `llm_compressor/` at commit a372a5b, Llama-3.1-8B-Instruct FP16, threshold 3.0,
run in `.venv-v1` (torch 2.16.0+cu132, transformers 4.57.6; full pins in `requirements-v1.txt`).
Timings exclude model load and a warm-up compress/decompress (torch.compile).

| file | bytes | codec | BPC | ratio | compress | decompress | round-trip |
|---|---:|---|---:|---:|---:|---:|---|
| news_2025.txt | 14,547 | **hybrid-v1** | **0.746** | **10.73x** | 167 B/s | 245 B/s | yes |
| | | brotli-11 | 2.625 | 3.05x | 0.87 MB/s | 146 MB/s | yes |
| | | zstd-19 | 3.300 | 2.42x | 4.9 MB/s | 426 MB/s | yes |
| | | xz-9e | 3.326 | 2.41x | 0.38 MB/s | 55 MB/s | yes |
| arxiv_2026_12.txt (first 32 KB) | 32,768 | **hybrid-v1** | **0.967** | 8.28x | 187 B/s | 221 B/s | **NO** (byte 1483) |
| arxiv_2026_12.txt (full) | 1,383,147 | brotli-11 | 2.340 | 3.42x | 0.63 MB/s | 385 MB/s | yes |
| | | xz-9e | 2.386 | 3.35x | 3.4 MB/s | 107 MB/s | yes |
| | | zstd-19 | 2.415 | 3.31x | 3.9 MB/s | 656 MB/s | yes |
| enwik8 (first 32 KB) | 32,768 | **hybrid-v1** | **0.820** | 9.76x | 218 B/s | 218 B/s | yes |
| enwik8_1M | 1,000,000 | brotli-11 | 2.248 | 3.56x | 0.58 MB/s | 334 MB/s | yes |
| | | xz-9e | 2.326 | 3.44x | 3.7 MB/s | 101 MB/s | yes |
| | | zstd-19 | 2.401 | 3.33x | 4.2 MB/s | 579 MB/s | yes |

Classical codecs on a 32 KB slice compress worse than on the full file, so for a fair comparison the
v2 runs should be measured on the full files.

## Findings

1. **The paper's main news result reproduces exactly:** 1,356 bytes, 10.73x, 0.7457 BPC.
   `news_2025.txt` matches the SHA-256 in the paper's Appendix A.
2. **The paper's zstd-19 baseline does not reproduce.** Table 3 says 3.10x / 2.58 BPC. Library and CLI
   (`-19`, `--long`, `--ultra -22`) all give 6,005 bytes = **2.42x / 3.30 BPC**. Hybrid-LLM's lead over
   zstd is therefore larger than reported (4.4x smaller, not 3.5x). The only codec near 3.1x is
   brotli-11 (3.05x), which ships a built-in English dictionary.
3. **v1 is not lossless on all text.** `tokenizer.decode()` defaults to
   `clean_up_tokenization_spaces=True` (Llama 3.1, transformers 4.x), which deletes spaces such as the
   one in `"Y ?"`. This affects 2 of 196 arXiv blocks and 6 of 194 enwik8 blocks (2 KB each).
   `clean_up_tokenization_spaces=False` fixes every case tested.
4. **v1 corrupts multi-byte UTF-8 split across a 2048-byte block boundary.** Both halves fail
   `.decode()`, fall back to zstd, and are decoded with `errors="replace"` (see
   `tests/test_roundtrip.py::utf8_split_2048`).
5. **Speed:** about 0.2 KB/s in both directions, so 1 MB takes about 80 minutes each way. The forward
   pass is 97.6% of the time (19.5 ms per token, at the weight-bandwidth limit for batch 1). See
   `results/profile_v1.json` and `tasks.md`.
6. **Fast prefill encode is not available on this model and stack.** Prefill and step logits differ
   at 100% of positions after 3-decimal rounding (max |Δ| = 0.84).
7. The Canterbury corpus server returned 503 all day, so alice29 and the rest of Table 2 are still
   pending. Rerun `bench/fetch_corpora.py`.

## Reproduce

```bash
uv venv --python 3.12 .venv-v1 && uv pip install --python .venv-v1/bin/python -r bench/requirements-v1.txt
python bench/fetch_corpora.py
HF_HUB_OFFLINE=1 .venv-v1/bin/python bench/run.py --codec hybrid-v1 --files unseen/news_2025.txt
.venv/bin/python bench/run.py --codec zstd-19 xz-9e brotli-11
RUN_GPU=1 .venv-v1/bin/python -m pytest -q tests/
HF_HUB_OFFLINE=1 .venv-v1/bin/python bench/profile_v1.py
python bench/report.py
```
