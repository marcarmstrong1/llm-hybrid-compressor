# Portable compressors, head to head

hzip's portable presets against the two other LLM compressors whose archives decode identically on
different hardware: [Taco](https://github.com/tac0mania/taco) (integer GPT-2) and
[TurboNacrith](https://github.com/robtacconelli/TurboNacrith) (integer SmolLM2-135M). Each tool is run
through its own command line on the same files and the same GPU, and every result was checked byte for
byte after decompression. Results: [`results_2026-12-28.jsonl`](results_2026-12-28.jsonl).

Measured 2026-12-28 on one RTX 6000 Ada (driver 595.99), x86-64 Linux:

| tool | version | backend |
|---|---|---|
| hzip `portable`, `portable-fast` | v0.4.0 | CUDA, kernel level 2 |
| Taco | commit `77894b9` (2026-10-20), `--profile text` | CUDA |
| TurboNacrith | commit `b44d7b2` (2026-12-11), default 32 streams | Vulkan (its only GPU backend) |

Bits per byte (lower is better), then compress / decompress KB/s:

| file | hzip `portable` | hzip `portable-fast` | TurboNacrith | Taco |
|---|---|---|---|---|
| news, Dec 2025 (14.5 KB) | **0.829** | 0.952 | 1.024 | 1.055 |
| arXiv, Dec 2026 (1.38 MB) | **0.930** · 43 / 44 | 0.994 · 79 / 81 | 1.096 · 65 / 16 | 1.344 · **524 / 169** |
| enwik8, first 1 MB | **0.808** · 39 / 39 | 0.935 · 42 / 42 | 0.847 · 52 / 12 | 1.225 · 386 / 89 |
| alice29.txt | 0.974 | 1.140 | **0.960** | 2.048 |

Our runs reproduce the published figures: Taco 2.05 on alice29 (exact); TurboNacrith 0.847 on the
first 1 MB of enwik8 (published 0.838) and 0.960 on alice29 (published 0.944, with fewer streams).

- hzip `portable` is the densest on every file except alice29: about 15% smaller than TurboNacrith
  and 30% smaller than Taco on arXiv.
- Taco is the fastest by far: it decompresses about 4x faster than hzip, at 45% larger output.
- On arXiv, `portable-fast` is denser, faster to compress and 5x faster to decompress than TurboNacrith.

Caveats: one GPU model; single runs; wall times include each program's start-up, which dominates on
the small files; TurboNacrith's densest setting (`--streams 1`) was not run.

## Reproduce

Both tools are Rust; you need rustup, a C compiler, CMake and uv.

```bash
mkdir thirdparty && cd thirdparty
git clone https://github.com/tac0mania/taco && git clone https://github.com/robtacconelli/TurboNacrith
(cd taco && uv run --project tools python -m baseline.fetch && uv run --project tools python -m convert.gpt2 \
   && cargo build --release --locked -p taco-cli)          # gpt2.hsm sha256 must be aaa03eb9...a5c2
(cd TurboNacrith && cargo build --release --locked -p tn-cli \
   && target/release/tn model download --model-dir ../tnmodel)
cd ..
for t in hzip-portable hzip-portable-fast taco tn; do
  H2H_TOOLS=thirdparty python bench/portable_h2h/run.py $t news_2025.txt alice29.txt enwik8_1M arxiv_2026_12.txt
done >> results.jsonl
```

TurboNacrith numbers its GPUs through Vulkan, not CUDA; with several GPUs the script waits until all are
idle and maps the numbering with a short probe run.
